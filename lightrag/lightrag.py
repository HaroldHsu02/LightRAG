"""
LightRAG 核心模块 - 主协调器类

【文件作用】
这是 LightRAG 框架最核心的文件，定义了 LightRAG 主类。
LightRAG 是一个基于知识图谱的 RAG（检索增强生成）框架，
它从文档中提取实体和关系，构建知识图谱，然后利用多种检索模式进行智能问答。

【什么是 RAG（检索增强生成）？】
RAG = Retrieval-Augmented Generation，即"检索增强生成"。
普通的大语言模型（如 GPT）只能根据训练时学到的知识回答问题。
RAG 技术让模型在回答前先"检索"相关文档，然后基于检索到的内容生成答案，
这样就能回答关于私有数据/最新信息的问题。

【什么是知识图谱？】
知识图谱是一种用"节点"（实体）和"边"（关系）表示知识的图结构。
例如：(北京) --[是首都]--> (中国)
LightRAG 自动从文档中提取这样的实体和关系，构建知识图谱。

【类继承结构】
LightRAG 类由多个 Mixin（混入类）组合而成：
LightRAG → _RoleLLMMixin → _StorageMigrationMixin → _PipelineMixin → object
- _RoleLLMMixin: 管理不同角色的 LLM 配置（如提取用、查询用、摘要用）
- _StorageMigrationMixin: 处理数据格式迁移
- _PipelineMixin: 文档处理管道（解析、分块、入队）
"""

# 【from __future__ import annotations】
# 这行代码启用"延迟注解求值"功能。
# 效果：在类型提示中可以使用尚未定义的类名（前向引用），
# 而不需要用引号包裹。例如可以写 def f(x: LightRAG) 而不是 def f(x: 'LightRAG')
from __future__ import annotations

# 导入 traceback 模块 - 用于获取和打印异常堆栈跟踪信息（错误发生的详细调用链）
import traceback
# 导入 asyncio 模块 - Python 的异步编程核心库
# 【什么是异步编程？】
# 普通（同步）代码：执行到网络请求时会"卡住"等待，期间什么都不能做。
# 异步代码：遇到网络请求时先"挂起"，去处理其他任务，等请求完成后再回来继续。
# 这样可以同时处理大量 I/O 操作（如同时向多个 LLM 发送请求），大幅提升效率。
import asyncio
# 导入 os 模块 - 用于操作系统相关功能（如读取环境变量、创建目录、检查文件是否存在）
import os
# 导入 time 模块 - 用于时间相关操作（如计算代码执行耗时）
import time
# 导入 warnings 模块 - 用于向用户发出弃用警告（某些功能即将被移除）
import warnings
# 从 copy 模块导入 deepcopy 函数 - 创建对象的"深度副本"（完全独立的复制品）
# 【深拷贝 vs 浅拷贝】
# 浅拷贝：只复制最外层，内部嵌套对象仍然共享引用
# 深拷贝：递归复制所有层级，完全独立，修改副本不影响原始对象
from copy import deepcopy

# 尝试导入 httpx 库（一个现代的 HTTP 客户端库，用于发送网络请求）
# 使用 try/except 是因为 httpx 是可选依赖，如果用户没安装也不会报错
try:
    import httpx
except Exception:  # pragma: no cover - optional dependency
    httpx = None  # 如果导入失败，设为 None，后续代码会检查是否可用
# 从 dataclasses 模块导入多个工具：
# - InitVar: 声明"仅在初始化时使用的变量"（不会成为实例属性）
# - asdict: 将 dataclass 实例转换为字典
# - dataclass: 装饰器，自动生成 __init__、__repr__ 等方法
#   【什么是 dataclass？】
#   dataclass 是 Python 3.7+ 的语法糖，用简单的类变量声明自动生成构造函数。
#   不需要手写 self.xxx = xxx，只需声明字段名和类型即可。
# - field: 为 dataclass 字段提供额外配置（如默认值工厂）
# - replace: 基于现有实例创建新实例，只修改指定字段
from dataclasses import InitVar, asdict, dataclass, field, replace
# 导入日期时间工具：datetime（日期时间对象）、timezone（时区信息）
from datetime import datetime, timezone
# 导入 partial（偏函数）- 用于"预填充"函数的部分参数，生成新函数
# 例如：partial(add, 1) 生成一个新函数，调用时只需传第二个参数
from functools import partial
# 从 typing 模块导入类型提示工具：
# 【什么是类型提示？】
# 类型提示是 Python 3.5+ 引入的注解语法，用于标明变量/参数/返回值的预期类型。
# 它不会在运行时强制检查，但能帮助 IDE 提供代码补全和错误检测。
from typing import (
    Any,           # 表示"任意类型"
    AsyncIterator, # 异步迭代器（可以用 async for 遍历的对象）
    Awaitable,     # 可等待对象（可以用 await 等待的对象）
    Callable,      # 可调用对象（函数、方法等）
    Coroutine,     # 协程对象（async def 函数的返回值）
    Iterator,      # 同步迭代器（可以用 for 遍历的对象）
    TypeVar,       # 类型变量（用于泛型编程）
    cast,          # 类型转换（仅用于类型检查器，运行时无效）
    final,         # 装饰器，标记类不可被继承
    Literal,       # 字面量类型（值只能是列出的几个选项之一）
    Mapping,       # 映射类型（如字典 dict）
    Optional,      # 可选类型（值可以是指定类型或 None）
    List,          # 列表类型
    Dict,          # 字典类型
    Union,         # 联合类型（值可以是多种类型之一）
)
# 从 lightrag.prompt 模块导入提示词相关工具：
# - PROMPTS: 包含所有预定义提示词模板的字典（用于指导 LLM 执行各种任务）
# - get_default_entity_extraction_prompt_profile: 获取默认的实体提取提示词配置
# - resolve_entity_extraction_prompt_profile: 解析并确定最终使用的实体提取提示词配置
# - validate_entity_extraction_prompt_profile_for_mode: 验证提示词配置是否兼容当前模式（JSON/文本）
from lightrag.prompt import (
    PROMPTS,
    get_default_entity_extraction_prompt_profile,
    resolve_entity_extraction_prompt_profile,
    validate_entity_extraction_prompt_profile_for_mode,
)
# 从 lightrag.constants 模块导入各种默认配置常量：
# 这些常量定义了系统的各种默认参数值，用户可以通过环境变量覆盖它们
from lightrag.constants import (
    DEFAULT_CHUNK_P_SIZE,              # 段落语义分块的默认 token 大小
    DEFAULT_MAX_GLEANING,              # 实体提取的最大"拾遗"次数（对模糊内容多次尝试提取）
    DEFAULT_MAX_EXTRACTION_RECORDS,    # 每次 LLM 响应的最大实体+关系记录数
    DEFAULT_MAX_EXTRACTION_ENTITIES,   # 每次 LLM 响应的最大实体数
    DEFAULT_FORCE_LLM_SUMMARY_ON_MERGE, # 合并实体时强制使用 LLM 生成摘要的阈值
    DEFAULT_TOP_K,                     # 查询时检索的实体/关系数量
    DEFAULT_CHUNK_TOP_K,               # 查询时检索的文本块数量
    DEFAULT_MAX_ENTITY_TOKENS,         # 上下文中实体信息的最大 token 数
    DEFAULT_MAX_RELATION_TOKENS,       # 上下文中关系信息的最大 token 数
    DEFAULT_MAX_TOTAL_TOKENS,          # 上下文的最大总 token 数
    DEFAULT_SUMMARY_PRIORITY,          # 摘要生成的优先级
    DEFAULT_COSINE_THRESHOLD,          # 余弦相似度阈值（向量检索的最低相似度要求）
    DEFAULT_RELATED_CHUNK_NUMBER,      # 从单个实体/关系获取的相关文本块数量
    DEFAULT_KG_CHUNK_PICK_METHOD,      # 知识图谱文本块选择方法（按权重/按向量相似度）
    DEFAULT_MIN_RERANK_SCORE,          # 重排序的最低分数阈值
    DEFAULT_SUMMARY_MAX_TOKENS,        # 实体/关系描述的最大 token 数
    DEFAULT_SUMMARY_CONTEXT_SIZE,      # 每次 LLM 响应的最大 token 数
    DEFAULT_SUMMARY_LENGTH_RECOMMENDED, # LLM 摘要输出的推荐长度
    DEFAULT_MAX_ASYNC,                 # 最大并发异步调用数
    DEFAULT_MAX_PARALLEL_INSERT,       # 最大并行插入数
    DEFAULT_MAX_GRAPH_NODES,           # 知识图谱查询返回的最大节点数
    DEFAULT_MAX_SOURCE_IDS_PER_ENTITY, # 每个实体的最大来源文本块 ID 数
    DEFAULT_MAX_SOURCE_IDS_PER_RELATION, # 每个关系的最大来源文本块 ID 数
    DEFAULT_SUMMARY_LANGUAGE,          # 摘要生成的默认语言
    DEFAULT_LLM_TIMEOUT,               # LLM 请求超时时间（秒）
    DEFAULT_EMBEDDING_TIMEOUT,         # 嵌入请求超时时间（秒）
    DEFAULT_RERANK_TIMEOUT,            # 重排序请求超时时间（秒）
    DEFAULT_SOURCE_IDS_LIMIT_METHOD,   # 来源 ID 限制策略（保留旧的/先入先出）
    DEFAULT_MAX_FILE_PATHS,            # 实体/关系中存储的最大文件路径数
    DEFAULT_MAX_PARALLEL_ANALYZE,      # 多模态分析的最大并行数
    DEFAULT_MAX_PARALLEL_PARSE_NATIVE, # 原生解析器的最大并行数
    DEFAULT_MAX_PARALLEL_PARSE_MINERU, # MinerU 解析器的最大并行数
    DEFAULT_MAX_PARALLEL_PARSE_DOCLING, # Docling 解析器的最大并行数
    DEFAULT_QUEUE_SIZE_PARSE,          # 解析队列大小
    DEFAULT_QUEUE_SIZE_ANALYZE,        # 分析队列大小
    DEFAULT_QUEUE_SIZE_INSERT,         # 插入队列大小
    DEFAULT_FILE_PATH_MORE_PLACEHOLDER, # 文件路径超出限制时的占位符文本
)
# 导入环境变量读取工具 - 从环境变量中获取配置值，支持类型转换和默认值
from lightrag.utils import get_env_value

# 从知识图谱存储模块导入存储实现验证函数
# 用于检查用户配置的存储后端名称是否合法
from lightrag.kg import (
    verify_storage_implementation,
)


# 从共享存储模块导入命名空间管理工具：
# - get_namespace_data: 获取指定命名空间的共享数据
# - get_default_workspace: 获取默认工作空间名称
# - set_default_workspace: 设置默认工作空间
# - get_namespace_lock: 获取命名空间级别的异步锁（防止并发冲突）
# - get_storage_keyed_lock: 获取基于键的存储锁
from lightrag.kg.shared_storage import (
    get_namespace_data,
    get_default_workspace,
    set_default_workspace,
    get_namespace_lock,
    get_storage_keyed_lock,
)

# 从基础模块导入抽象基类和核心数据结构：
# 【什么是抽象基类（ABC）？】
# 抽象基类定义了"接口规范"——子类必须实现哪些方法。
# 就像"合同"一样，规定了存储后端必须提供哪些功能。
from lightrag.base import (
    BaseGraphStorage,      # 图存储抽象基类（存储知识图谱的节点和边）
    BaseKVStorage,         # 键值存储抽象基类（存储文档、文本块、缓存等）
    BaseVectorStorage,     # 向量存储抽象基类（存储嵌入向量，用于相似度搜索）
    DocProcessingStatus,   # 文档处理状态枚举（PENDING/PROCESSING/PROCESSED/FAILED）
    DocStatus,             # 文档状态数据类
    DocStatusStorage,      # 文档状态存储抽象基类
    QueryParam,            # 查询参数数据类（包含查询模式、top_k 等配置）
    StorageNameSpace,      # 存储命名空间接口（提供 index_done_callback 等方法）
    StoragesStatus,        # 存储状态枚举（NOT_CREATED/CREATED/INITIALIZED/FINALIZED）
    DeletionResult,        # 删除操作结果数据类
    OllamaServerInfos,     # Ollama 服务器信息配置
    QueryResult,           # 查询结果数据类
)
# 导入命名空间常量 - 定义了各种存储的命名空间名称（如 "kv_store_full_docs" 等）
from lightrag.namespace import NameSpace
# 导入默认的文本分块函数 - 按 token 数量将长文本切分成小块
from lightrag.chunker import chunking_by_token_size
# 从 operate 模块导入核心操作函数：
# - extract_entities: 从文本块中提取实体和关系（调用 LLM）
# - kg_query: 基于知识图谱的查询（local/global/hybrid/mix 模式）
# - naive_query: 纯向量检索查询（不使用知识图谱）
# - rebuild_knowledge_from_chunks: 从文本块重建知识图谱
from lightrag.operate import (
    extract_entities,
    kg_query,
    naive_query,
    rebuild_knowledge_from_chunks,
)
# 导入文档文件路径规范化工具
from lightrag.utils_pipeline import normalize_document_file_path
# 导入图字段分隔符常量（用于分隔实体名称、描述等字段）
from lightrag.constants import GRAPH_FIELD_SEP
# 导入索引刷新错误异常类（存储写入失败时抛出）
from lightrag.exceptions import IndexFlushError
# 从工具模块导入各种实用函数：
from lightrag.utils import (
    Tokenizer,                    # 分词器抽象基类（将文本转换为 token 序列）
    TiktokenTokenizer,            # 基于 tiktoken 的分词器实现（OpenAI 的分词库）
    EmbeddingFunc,                # 嵌入函数包装类（包含函数、维度、最大 token 等属性）
    always_get_an_event_loop,     # 获取或创建事件循环（异步编程的基础设施）
    compute_mdhash_id,            # 计算文本的 MD5 哈希 ID（用于生成唯一标识符）
    priority_limit_async_func_call, # 优先级限流装饰器（控制并发调用数量）
    sanitize_text_for_encoding,   # 清理文本中的非法字符（防止编码错误）
    check_storage_env_vars,       # 检查存储后端所需的环境变量是否已配置
    generate_track_id,            # 生成跟踪 ID（用于监控文档处理进度）
    convert_to_user_format,       # 将内部数据格式转换为用户友好格式
    logger,                       # 全局日志记录器（代替 print 输出）
    make_relation_vdb_ids,        # 生成关系的向量数据库 ID
    subtract_source_ids,          # 从来源 ID 集合中减去指定 ID
    make_relation_chunk_key,      # 生成关系-文本块关联的键
    normalize_source_ids_limit_method, # 规范化来源 ID 限制方法
    normalize_string_list,        # 规范化字符串列表
)
# 导入知识图谱数据类型（包含节点和边的结构化数据）
from lightrag.types import KnowledgeGraph
# 导入 dotenv 库的 load_dotenv 函数 - 从 .env 文件加载环境变量
from dotenv import load_dotenv
# 导入文档处理管道 Mixin（包含文档解析、分块、入队等逻辑）
from lightrag.pipeline import _PipelineMixin
# 导入存储工厂函数 - 根据名称获取对应的存储类
from lightrag.kg.factory import get_storage_class
# 导入附加参数相关工具：
# - ObservableAddonParams: 可观察的附加参数字典（修改时自动触发回调）
# - normalize_addon_params: 规范化附加参数（填充默认值）
from lightrag.addon_params import (
    ObservableAddonParams,
    normalize_addon_params,
)
# 导入 LLM 角色管理相关工具：
# - ROLE_NAMES: 所有角色名称的集合（如 "default", "extract", "query", "summary" 等）
# - ROLES: 角色规格列表（包含每个角色的名称、环境前缀等信息）
# - RoleLLMConfig: 角色 LLM 配置数据类
# - RoleSpec: 角色规格数据类
# - _RoleLLMMixin: 角色 LLM 管理 Mixin（提供角色配置、重建等功能）
# - _RoleLLMState: 角色 LLM 运行时状态
from lightrag.llm_roles import (
    ROLE_NAMES,
    ROLES,
    RoleLLMConfig,
    RoleSpec,  # noqa: F401  # re-exported via lightrag/__init__.py
    _optional_env_int,
    _RoleLLMMixin,
    _RoleLLMState,
)
# 导入存储迁移 Mixin（处理旧版本数据格式到新版本的转换）
from lightrag.storage_migrations import _StorageMigrationMixin

# 加载当前目录下的 .env 文件中的环境变量
# override=False 表示如果操作系统已经设置了同名环境变量，则不覆盖（系统变量优先）
# 这样每个 LightRAG 实例可以有自己的 .env 配置文件
load_dotenv(dotenv_path=".env", override=False)

# 定义一个类型变量，用于泛型函数 _run_sync 的返回值类型推断
# 【什么是 TypeVar（类型变量）？】
# TypeVar 用于泛型编程，让函数可以处理任意类型并保持类型信息。
# 例如 _run_sync 的返回值类型与传入的协程返回值类型一致。
_SyncResultT = TypeVar("_SyncResultT")


def _run_sync(
    coro_factory: Callable[[], Coroutine[Any, Any, _SyncResultT]],
    *,
    sync_name: str,
    async_name: str,
    owning_loop: Optional[asyncio.AbstractEventLoop] = None,
) -> _SyncResultT:
    """从同步包装器中驱动异步协程执行完成。

    【函数作用】
    LightRAG 的核心方法都是异步的（如 ainsert、aquery），
    但为了兼容不使用异步的简单脚本，提供了同步版本（如 insert、query）。
    这个函数就是同步版本和异步版本之间的"桥梁"。

    【工作原理】
    1. 检查当前是否已在异步事件循环中（如果是则报错，因为不能嵌套）
    2. 获取或创建一个事件循环
    3. 用 loop.run_until_complete() 执行异步协程并等待结果

    【参数说明】
    - coro_factory: 一个无参函数，调用后返回要执行的协程对象
      （使用工厂模式是为了延迟创建协程，避免在检查失败时留下未等待的协程）
    - sync_name: 同步方法名称（用于错误提示，如 "insert"）
    - async_name: 对应的异步方法名称（用于错误提示，如 "ainsert"）
    - owning_loop: 存储初始化时绑定的事件循环（用于跨循环检测）

    【返回值】
    返回异步协程的执行结果。

    【可能抛出的异常】
    - RuntimeError: 如果在已运行的事件循环中调用，或从不同的事件循环调用
    """

    # 第一步：检查当前线程是否已有运行中的事件循环
    # asyncio.get_running_loop() 在没有运行循环时会抛出 RuntimeError
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass  # 没有运行中的循环 — 可以安全地驱动我们自己的循环
    else:
        # 如果已经有运行中的循环，则报错（不能嵌套调用 run_until_complete）
        raise RuntimeError(
            f"{sync_name}() cannot be called from within a running asyncio "
            f"event loop. Synchronous wrappers internally call "
            f"loop.run_until_complete(), which Python forbids while a loop is "
            f"already running on this thread. "
            f"Use `await {async_name}(...)` from async code instead."
        )
    # 第二步：获取或创建一个事件循环
    loop = always_get_an_event_loop()
    # 第三步：检查是否从不同的事件循环调用（跨循环检测）
    # 如果存储绑定的循环仍然打开，且当前要用的循环不是同一个，则报错
    if (
        owning_loop is not None
        and not owning_loop.is_closed()
        and loop is not owning_loop
    ):
        raise RuntimeError(
            f"{sync_name}() must run on the same event loop this LightRAG "
            f"instance was initialized on, but it is being driven from a "
            f"different loop — typically `loop.run_in_executor(None, "
            f"rag.{sync_name}, ...)`, or an asyncio loop running on another "
            f"thread. LightRAG's shared storage locks are bound to the original "
            f"loop, so running here would raise '<Lock> is bound to a different "
            f"event loop' or stall. "
            f"Use `await {async_name}(...)` on the original loop instead."
        )
    # 第四步：执行协程并等待完成，返回结果
    # coro_factory() 创建协程对象，run_until_complete() 驱动它执行到结束
    return loop.run_until_complete(coro_factory())


# ==================== LightRAG 主类定义 ====================
# 【装饰器说明】
# @final: 标记这个类不能被继承（不允许创建子类）
# @dataclass: 自动生成 __init__、__repr__、__eq__ 等方法
#   只需声明字段名和类型，不需要手写构造函数
#
# 【多重继承 / Mixin 模式】
# LightRAG 继承了 3 个 Mixin 类，每个 Mixin 提供一组相关功能：
# - _RoleLLMMixin: LLM 角色管理（不同任务用不同的 LLM 配置）
# - _StorageMigrationMixin: 数据格式迁移（升级时转换旧数据）
# - _PipelineMixin: 文档处理管道（解析、分块、入队、提取）
@final
@dataclass
class LightRAG(_RoleLLMMixin, _StorageMigrationMixin, _PipelineMixin):
    """LightRAG: 简单快速的检索增强生成框架。

    【使用示例】
    ```python
    rag = LightRAG(
        working_dir="./storage",
        llm_model_func=gpt_4o_mini_complete,  # LLM 函数
        embedding_func=openai_embed,           # 嵌入函数
    )
    await rag.initialize_storages()  # 必须调用！初始化存储
    await rag.ainsert("你的文档内容")  # 插入文档
    result = await rag.aquery("你的问题")  # 查询
    ```
    """

    # ==================== 目录配置 ====================

    # 工作目录：所有缓存、临时文件、存储数据的存放位置
    # 默认值为 "./rag_storage"（当前目录下的 rag_storage 文件夹）
    working_dir: str = field(default="./rag_storage")
    """Directory where cache and temporary files are stored."""

    # ==================== 存储后端配置 ====================
    # 【什么是存储后端？】
    # LightRAG 支持多种存储引擎（如 JSON 文件、PostgreSQL、Neo4j 等）。
    # 通过配置不同的存储后端名称，可以切换底层存储引擎。

    # 键值存储后端名称（存储文档全文、文本块、LLM 缓存等）
    # 默认使用 JSON 文件存储，生产环境可换成 PGKVStorage 等
    kv_storage: str = field(default="JsonKVStorage")
    """Storage backend for key-value data."""

    # 向量存储后端名称（存储文本/实体/关系的嵌入向量，用于相似度搜索）
    # 【什么是向量嵌入？】
    # 将文本转换为一组数字（向量），语义相近的文本其向量也相近。
    # 通过计算向量之间的距离（余弦相似度）可以找到语义最相近的内容。
    vector_storage: str = field(default="NanoVectorDBStorage")
    """Storage backend for vector embeddings."""

    # 图存储后端名称（存储知识图谱的节点和边）
    # 默认使用 NetworkX（纯 Python 内存图库），生产环境可用 Neo4JStorage
    graph_storage: str = field(default="NetworkXStorage")
    """Storage backend for knowledge graphs."""

    # 文档状态存储后端名称（跟踪每个文档的处理进度：待处理/处理中/已完成/失败）
    doc_status_storage: str = field(default="JsonDocStatusStorage")
    """Storage type for tracking document processing statuses."""

    # ==================== 工作空间配置 ====================

    # 工作空间名称 - 用于数据隔离
    # 同一个存储后端中，不同 workspace 的数据互不干扰
    # 默认从环境变量 WORKSPACE 读取，如果没设置则为空字符串
    workspace: str = field(default_factory=lambda: os.getenv("WORKSPACE", ""))
    """Workspace for data isolation. Defaults to empty string if WORKSPACE environment variable is not set."""

    # 已弃用的日志配置参数（请使用 utils.py 中的 setup_logger 代替）
    # TODO: Deprecated, use setup_logger in utils.py instead
    log_level: int | None = field(default=None)
    log_file_path: str | None = field(default=None)

    # ==================== 查询参数配置 ====================
    # 这些参数控制查询时的检索行为，如检索多少条结果、上下文大小等

    # 每次查询检索的实体/关系数量（从知识图谱中取多少个最相关的实体和关系）
    # 值越大，提供给 LLM 的上下文越丰富，但 token 消耗也越多
    top_k: int = field(default=get_env_value("TOP_K", DEFAULT_TOP_K, int))
    """Number of entities/relations to retrieve for each query."""

    # 上下文中最大文本块数量（检索多少个原始文本块提供给 LLM）
    chunk_top_k: int = field(
        default=get_env_value("CHUNK_TOP_K", DEFAULT_CHUNK_TOP_K, int)
    )
    """Maximum number of chunks in context."""

    # 上下文中实体信息的最大 token 数（限制实体描述占用的空间）
    max_entity_tokens: int = field(
        default=get_env_value("MAX_ENTITY_TOKENS", DEFAULT_MAX_ENTITY_TOKENS, int)
    )
    """Maximum number of tokens for entity in context."""

    # 上下文中关系信息的最大 token 数（限制关系描述占用的空间）
    max_relation_tokens: int = field(
        default=get_env_value("MAX_RELATION_TOKENS", DEFAULT_MAX_RELATION_TOKENS, int)
    )
    """Maximum number of tokens for relation in context."""

    # 上下文的最大总 token 数（包括系统提示、实体、关系和文本块的总和）
    # 这个值不能超过 LLM 的上下文窗口大小
    max_total_tokens: int = field(
        default=get_env_value("MAX_TOTAL_TOKENS", DEFAULT_MAX_TOTAL_TOKENS, int)
    )
    """Maximum total tokens in context (including system prompt, entities, relations and chunks)."""

    # 余弦相似度阈值 - 向量检索时的最低相似度要求
    # 只有相似度超过这个阈值的结果才会被返回（过滤不相关的结果）
    cosine_threshold: int = field(
        default=get_env_value("COSINE_THRESHOLD", DEFAULT_COSINE_THRESHOLD, int)
    )
    """Cosine threshold of vector DB retrieval for entities, relations and chunks."""

    # 从单个实体或关系获取的相关文本块数量
    related_chunk_number: int = field(
        default=get_env_value("RELATED_CHUNK_NUMBER", DEFAULT_RELATED_CHUNK_NUMBER, int)
    )
    """Number of related chunks to grab from single entity or relation."""

    # 知识图谱文本块选择方法：
    # - 'WEIGHT': 按权重选择（根据实体/关系与文本块的关联强度）
    # - 'VECTOR': 按向量相似度选择（用嵌入向量计算相似度）
    kg_chunk_pick_method: str = field(
        default=get_env_value("KG_CHUNK_PICK_METHOD", DEFAULT_KG_CHUNK_PICK_METHOD, str)
    )
    """Method for selecting text chunks: 'WEIGHT' for weight-based selection, 'VECTOR' for embedding similarity-based selection."""

    # 是否在发送给 LLM 的文本块 JSON 中附加父级标题路径
    # 例如："第一章 > 1.1 节 > 1.1.2 小节"，帮助 LLM 理解文本块的位置上下文
    enable_content_headings: bool = field(
        default_factory=lambda: get_env_value("ENABLE_CONTENT_HEADINGS", True, bool)
    )
    """Append each chunk's parent heading path as a `content_headings` field in the chunk JSON sent to the LLM."""

    # ==================== 实体提取配置 ====================
    # 这些参数控制从文档中提取实体和关系的行为

    # 最大"拾遗"次数 - 对模糊内容多次尝试提取实体
    # LLM 第一次可能漏掉一些实体，"拾遗"就是追问"还有没有遗漏的？"
    entity_extract_max_gleaning: int = field(
        default=get_env_value("MAX_GLEANING", DEFAULT_MAX_GLEANING, int)
    )
    """Maximum number of entity extraction attempts for ambiguous content."""

    # 每次 LLM 响应中实体+关系记录的最大数量上限
    # 防止 LLM 一次返回太多结果导致解析困难或内存溢出
    entity_extract_max_records: int = field(
        default=get_env_value(
            "MAX_EXTRACTION_RECORDS", DEFAULT_MAX_EXTRACTION_RECORDS, int
        )
    )
    """Per-response cap on total entity+relationship rows/records."""

    # 每次 LLM 响应中实体记录的最大数量上限
    entity_extract_max_entities: int = field(
        default=get_env_value(
            "MAX_EXTRACTION_ENTITIES", DEFAULT_MAX_EXTRACTION_ENTITIES, int
        )
    )
    """Per-response cap on entity rows/objects."""

    # 合并实体时强制使用 LLM 生成摘要的阈值
    # 当同一实体的描述来源超过这个数量时，调用 LLM 生成统一摘要
    force_llm_summary_on_merge: int = field(
        default=get_env_value(
            "FORCE_LLM_SUMMARY_ON_MERGE", DEFAULT_FORCE_LLM_SUMMARY_ON_MERGE, int
        )
    )

    # ==================== 文本分块配置 ====================
    # 【什么是文本分块？】
    # 文档通常很长，不能直接发给 LLM（有 token 限制）。
    # 分块就是把长文档切成多个小片段（chunk），每个片段可以独立处理。
    # 分块策略影响检索质量：太大则不精确，太小则丢失上下文。

    # 每个文本块的最大 token 数（分块时如果超过这个大小就会继续切分）
    # None 表示使用 addon_params['chunker']['chunk_token_size'] 中的配置
    chunk_token_size: int | None = field(default=None)
    """Maximum number of tokens per text chunk when splitting documents.

    ``None`` means "use ``addon_params['chunker']['chunk_token_size']``"
    (env-driven via ``CHUNK_SIZE``).  When the constructor is given a
    non-None value it overlays onto ``addon_params['chunker']`` in
    ``__post_init__`` so the per-document ``chunk_options`` snapshot
    actually picks it up.  Always an ``int`` after construction —
    back-filled from the resolved chunker config so legacy readers
    (``self.chunk_token_size``) keep working."""

    # 相邻文本块之间的重叠 token 数
    # 【为什么要重叠？】
    # 如果一句话刚好被切在两个块的边界，重叠可以确保这句话在两个块中都完整存在，
    # 避免丢失边界处的语义信息。
    chunk_overlap_token_size: int | None = field(default=None)
    """Number of overlapping tokens between consecutive text chunks (F-strategy semantics).

    ``None`` means "use the per-strategy default in
    ``addon_params['chunker']``" (env-driven via
    ``CHUNK_F_OVERLAP_SIZE`` / ``CHUNK_R_OVERLAP_SIZE`` falling back to
    ``CHUNK_OVERLAP_SIZE``).  When non-None at construction time, the
    value overlays onto every strategy sub-dict that natively takes
    ``chunk_overlap_token_size`` (``fixed_token``, ``recursive_character``)
    so the per-doc snapshot reflects the constructor choice.  Per-strategy
    chunker parameters (R / V separators, thresholds, overlap overrides,
    etc.) live in ``addon_params['chunker']`` and are documented in
    :func:`lightrag.parser.routing.default_chunker_config`.  Per-doc
    snapshots are persisted to ``full_docs[doc_id]['chunk_options']``
    at enqueue time."""

    # 分词器实例 - 用于将文本转换为 token 序列（计算 token 数量）
    # 如果为 None，会根据 tiktoken_model_name 自动创建 TiktokenTokenizer
    tokenizer: Optional[Tokenizer] = field(default=None)
    """
    A function that returns a Tokenizer instance.
    If None, and a `tiktoken_model_name` is provided, a TiktokenTokenizer will be created.
    If both are None, the default TiktokenTokenizer is used.
    """

    # tiktoken 分词时使用的模型名称（不同模型的 token 化方式略有不同）
    tiktoken_model_name: str = field(default="gpt-4o-mini")
    """Model name used for tokenization when chunking text with tiktoken. Defaults to `gpt-4o-mini`."""

    # 自定义分块函数 - 可以替换默认的分块逻辑
    # 【什么是 Callable 类型？】
    # Callable[[参数类型...], 返回类型] 表示一个函数类型。
    # 这里的分块函数接受 6 个参数，返回文本块字典列表（或其异步版本）。
    chunking_func: Callable[
        [
            Tokenizer,       # 分词器实例
            str,             # 要分块的文本内容
            Optional[str],   # 按哪个字符切分（None 表示按 token 数切分）
            bool,            # 是否仅按指定字符切分
            int,             # 重叠 token 数
            int,             # 每块最大 token 数
        ],
        Union[List[Dict[str, Any]], Awaitable[List[Dict[str, Any]]]],  # 返回值：同步或异步
    ] = field(default_factory=lambda: chunking_by_token_size)
    """
    Legacy chunking-function customization point. Synchronous or async.

    **When this function is actually invoked.** The chunker dispatch in
    ``_PipelineMixin.process_single_document`` is driven by the
    document's ``process_options``:

      - If ``process_options`` explicitly contains a chunking selector
        char (``F``/``R``/``V``/``P``), the dispatcher routes to a
        chunker that follows the new file-chunker contract — see
        :mod:`lightrag.chunker` (``chunking_by_fixed_token`` for ``F``,
        ``chunking_by_paragraph_semantic`` for ``P``; ``R``/``V`` are
        not yet implemented and fall back to ``F``). **This
        ``chunking_func`` is NOT called in that case** — it is a
        legacy escape hatch and is intentionally bypassed when the user
        opted into a specific strategy.

      - If ``process_options`` does **not** name a chunking strategy
        (empty string, or only non-chunking flags such as ``i`` / ``t``
        / ``e`` / ``!``), the dispatcher invokes this ``chunking_func``
        with the legacy 6-arg signature below. This is the path taken
        by direct ``ainsert(text)`` calls and by any document whose
        ``process_options`` simply does not select a chunker.

    The presence/absence of the selector is exposed by
    :attr:`lightrag.parser.routing.ProcessOptions.chunking_explicit`.

    **Signature** — preserved unchanged from earlier LightRAG releases
    so externally-supplied chunkers continue to drop in without edits:

        - `tokenizer`: A Tokenizer instance to use for tokenization.
        - `content`: The text to be split into chunks.
        - `split_by_character`: The character to split the text on. If
          None, the text is split into chunks of `chunk_token_size`
          tokens.
        - `split_by_character_only`: If True, the text is split only on
          the specified character.
        - `chunk_overlap_token_size`: The number of overlapping tokens
          between consecutive chunks.
        - `chunk_token_size`: The maximum number of tokens per chunk.

    The function should return a list of dictionaries (or an awaitable
    that resolves to one), each containing:

        - `tokens` (int): The number of tokens in the chunk.
        - `content` (str): The text content of the chunk.
        - `chunk_order_index` (int): Zero-based index indicating the
          chunk's order in the document.

    Defaults to :func:`lightrag.chunker.chunking_by_token_size`.
    """

    # ==================== 嵌入（Embedding）配置 ====================
    # 【什么是嵌入（Embedding）？】
    # 嵌入是将文本转换为一组数字（向量）的过程。
    # 语义相近的文本，其向量在数学空间中也相近。
    # 这是实现"语义搜索"的基础——不只看关键词是否匹配，而是理解含义是否相近。

    # 嵌入函数 - 将文本转换为向量的函数（必须在使用前设置）
    # 例如 OpenAI 的 text-embedding-3-small 模型
    embedding_func: EmbeddingFunc | None = field(default=None)
    """Function for computing text embeddings. Must be set before use."""

    # 嵌入模型的 token 限制（自动从 embedding_func.max_token_size 获取）
    # init=False 表示这个字段不通过构造函数传入，而是内部自动设置
    embedding_token_limit: int | None = field(default=None, init=False)
    """Token limit for embedding model. Set automatically from embedding_func.max_token_size in __post_init__."""

    # 嵌入计算的批次大小（一次发送多少条文本给嵌入 API）
    # 批次越大效率越高，但可能超过 API 限制
    embedding_batch_num: int = field(default=int(os.getenv("EMBEDDING_BATCH_NUM", 10)))
    """Batch size for embedding computations."""

    # 嵌入函数的最大并发调用数（同时发送多少个嵌入请求）
    embedding_func_max_async: int = field(
        default=int(os.getenv("EMBEDDING_FUNC_MAX_ASYNC", 8))
    )
    """Maximum number of concurrent embedding function calls."""

    # 嵌入缓存配置 - 避免对相同/相似文本重复计算嵌入向量（节省 API 调用费用）
    embedding_cache_config: dict[str, Any] = field(
        default_factory=lambda: {
            "enabled": False,              # 是否启用缓存
            "similarity_threshold": 0.95,  # 相似度达到多少时复用缓存（0.95 = 95% 相似）
            "use_llm_check": False,        # 是否用 LLM 验证缓存的嵌入是否可用
        }
    )
    """Configuration for embedding cache.
    - enabled: If True, enables caching to avoid redundant computations.
    - similarity_threshold: Minimum similarity score to use cached embeddings.
    - use_llm_check: If True, validates cached embeddings using an LLM.
    """

    # 嵌入请求的默认超时时间（秒）- 超过这个时间没响应就放弃
    default_embedding_timeout: int = field(
        default=int(os.getenv("EMBEDDING_TIMEOUT", DEFAULT_EMBEDDING_TIMEOUT))
    )

    # ==================== LLM（大语言模型）配置 ====================
    # 【什么是 LLM？】
    # LLM = Large Language Model，大语言模型（如 GPT-4、Claude 等）。
    # LightRAG 用 LLM 来：1) 从文档中提取实体和关系  2) 生成最终答案  3) 生成摘要

    # LLM 模型函数 - 用于与大语言模型交互的函数（必须在使用前设置）
    # 例如 gpt_4o_mini_complete、ollama_model_complete 等
    llm_model_func: Callable[..., object] | None = field(default=None)
    """Function for interacting with the large language model (LLM). Must be set before use."""

    # 按角色配置的 LLM 覆盖设置
    # 【什么是角色（Role）？】
    # LightRAG 中不同的任务（提取、查询、摘要等）可以使用不同的 LLM 配置。
    # 例如：提取用便宜的小模型，查询用强大的大模型。
    role_llm_configs: dict[str, RoleLLMConfig | dict[str, Any]] | None = field(
        default=None
    )
    """Per-role LLM overrides keyed by role name (see :data:`ROLES`).

    Each entry is a :class:`RoleLLMConfig` (or a plain dict with the same
    keys ``func`` / ``kwargs`` / ``max_async`` / ``timeout``). Any field left
    as ``None`` falls back to the corresponding base LLM setting. Roles not
    present in the dict are wrapped from the base ``llm_model_func`` and
    pick up ``{ROLE_PREFIX}_MAX_ASYNC_LLM`` env defaults."""

    # LLM 模型名称（用于日志和缓存标识）
    llm_model_name: str = field(default="gpt-4o-mini")
    """Name of the LLM model used for generating responses."""

    # 实体/关系描述的最大 token 数（摘要时的输出长度限制）
    summary_max_tokens: int = field(
        default=int(os.getenv("SUMMARY_MAX_TOKENS", DEFAULT_SUMMARY_MAX_TOKENS))
    )
    """Maximum tokens allowed for entity/relation description."""

    # 每次 LLM 响应的最大 token 数（输入上下文大小限制）
    summary_context_size: int = field(
        default=int(os.getenv("SUMMARY_CONTEXT_SIZE", DEFAULT_SUMMARY_CONTEXT_SIZE))
    )
    """Maximum number of tokens allowed per LLM response."""

    # LLM 摘要输出的推荐长度
    summary_length_recommended: int = field(
        default=int(
            os.getenv("SUMMARY_LENGTH_RECOMMENDED", DEFAULT_SUMMARY_LENGTH_RECOMMENDED)
        )
    )
    """Recommended length of LLM summary output."""

    # LLM 的最大并发调用数（同时发送多少个请求给 LLM）
    # 值越大处理越快，但可能触发 API 速率限制
    llm_model_max_async: int = field(
        default=int(
            os.getenv("MAX_ASYNC_LLM", os.getenv("MAX_ASYNC", DEFAULT_MAX_ASYNC))
        )
    )
    """Maximum number of concurrent LLM calls."""

    # 传递给 LLM 函数的额外关键字参数（如 temperature、top_p 等）
    llm_model_kwargs: dict[str, Any] = field(default_factory=dict)
    """Additional keyword arguments passed to the LLM model function."""

    # LLM 请求的默认超时时间（秒）
    default_llm_timeout: int = field(
        default=int(os.getenv("LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT))
    )

    # 实体提取是否使用 JSON 结构化输出（而不是基于分隔符的文本格式）
    # JSON 模式更慢但提取质量更高，特别适合小模型
    entity_extraction_use_json: bool = field(
        default=os.getenv("ENTITY_EXTRACTION_USE_JSON", "false").lower() == "true"
    )
    """When True, entity extraction uses JSON structured output instead of delimiter-based text.
    JSON mode is slower but significantly improves extraction quality and compatibility with smaller models.
    Providers with native structured output support (OpenAI, Ollama, Gemini) will use their
    native capabilities. Other providers rely on JSON-formatted prompts with json_repair parsing.
    Default: False. Set ENTITY_EXTRACTION_USE_JSON=true in .env to enable."""

    # ==================== 重排序（Rerank）配置 ====================
    # 【什么是重排序？】
    # 向量检索返回的结果可能不够精确。重排序用专门的模型对检索结果重新打分排序，
    # 把最相关的结果排在前面，提高最终答案的质量。

    # 重排序模型函数（可选）- 对检索结果进行二次排序
    # 所有重排序配置（模型名、API 密钥、top_k 等）都应包含在这个函数中
    rerank_model_func: Callable[..., object] | None = field(default=None)
    """Function for reranking retrieved documents. All rerank configurations (model name, API keys, top_k, etc.) should be included in this function. Optional."""

    # 重排序的最大并发调用数
    rerank_model_max_async: int = field(
        default=int(
            os.getenv(
                "MAX_ASYNC_RERANK",
                os.getenv("MAX_ASYNC_LLM", os.getenv("MAX_ASYNC", DEFAULT_MAX_ASYNC)),
            )
        )
    )
    """Maximum number of concurrent rerank calls.
    Falls back to MAX_ASYNC_LLM when MAX_ASYNC_RERANK is unset
    (MAX_ASYNC is still accepted as a deprecated alias)."""

    # 重排序请求的超时时间（秒）- 重排序比 LLM 生成快得多，所以超时时间更短
    default_rerank_timeout: int = field(
        default=int(os.getenv("RERANK_TIMEOUT", DEFAULT_RERANK_TIMEOUT))
    )
    """Rerank request timeout in seconds.
    Independent from LLM_TIMEOUT since reranker calls are much shorter
    than full LLM generation."""

    # 重排序最低分数阈值 - 低于这个分数的结果会被过滤掉
    min_rerank_score: float = field(
        default=get_env_value("MIN_RERANK_SCORE", DEFAULT_MIN_RERANK_SCORE, float)
    )
    """Minimum rerank score threshold for filtering chunks after reranking."""

    # ==================== 存储选项配置 ====================

    # 向量数据库存储的额外参数（如相似度阈值等）
    vector_db_storage_cls_kwargs: dict[str, Any] = field(default_factory=dict)
    """Additional parameters for vector database storage."""

    # 是否启用 LLM 响应缓存（避免相同问题重复调用 LLM，节省费用）
    enable_llm_cache: bool = field(default=True)
    """Enables caching for LLM responses to avoid redundant computations."""

    # 是否为实体提取步骤启用缓存（减少重复提取的 LLM 调用成本）
    enable_llm_cache_for_entity_extract: bool = field(default=True)
    """If True, enables caching for entity extraction steps to reduce LLM costs."""

    # VLM（视觉语言模型）多模态分析的主开关
    # 启用后可以处理文档中的图片（如用 VLM 描述图片内容）
    vlm_process_enable: bool = field(
        default_factory=lambda: get_env_value("VLM_PROCESS_ENABLE", False, bool)
    )
    """Master switch for VLM multimodal analysis (i/t/e items).

    When False, the pipeline emits a warning and skips every multimodal item
    without invoking the VLM. When True, the configured VLM binding must
    support image inputs.
    """

    # ==================== 扩展配置（并行处理和队列） ====================
    # 这些参数控制文档处理的并发度，影响处理速度和资源占用

    # 最大并行插入数（同时处理多少个文档的实体提取）
    # 值越大处理越快，但占用更多内存和 API 配额
    max_parallel_insert: int = field(
        default=int(os.getenv("MAX_PARALLEL_INSERT", DEFAULT_MAX_PARALLEL_INSERT))
    )
    """Maximum number of parallel insert operations."""

    # 原生解析器的最大并行数（同时解析多少个文件）
    max_parallel_parse_native: int = field(
        default=int(
            os.getenv(
                "MAX_PARALLEL_PARSE_NATIVE", str(DEFAULT_MAX_PARALLEL_PARSE_NATIVE)
            )
        )
    )
    # MinerU 解析器的最大并行数（MinerU 是一个外部 PDF 解析服务）
    max_parallel_parse_mineru: int = field(
        default=int(
            os.getenv(
                "MAX_PARALLEL_PARSE_MINERU", str(DEFAULT_MAX_PARALLEL_PARSE_MINERU)
            )
        )
    )
    # Docling 解析器的最大并行数（Docling 是另一个文档解析引擎）
    max_parallel_parse_docling: int = field(
        default=int(
            os.getenv(
                "MAX_PARALLEL_PARSE_DOCLING", str(DEFAULT_MAX_PARALLEL_PARSE_DOCLING)
            )
        )
    )
    # 多模态分析的最大并行数（同时用 VLM 分析多少张图片）
    max_parallel_analyze: int = field(
        default=int(
            os.getenv("MAX_PARALLEL_ANALYZE", str(DEFAULT_MAX_PARALLEL_ANALYZE))
        )
    )
    # 解析队列大小（等待解析的文档最多排队多少个）
    queue_size_parse: int = field(
        default=int(os.getenv("QUEUE_SIZE_PARSE", str(DEFAULT_QUEUE_SIZE_PARSE)))
    )
    # 分析队列大小（等待 VLM 分析的项目最多排队多少个）
    queue_size_analyze: int = field(
        default=int(os.getenv("QUEUE_SIZE_ANALYZE", str(DEFAULT_QUEUE_SIZE_ANALYZE)))
    )
    # 插入队列大小（等待实体提取的文档最多排队多少个）
    queue_size_insert: int = field(
        default=int(os.getenv("QUEUE_SIZE_INSERT", str(DEFAULT_QUEUE_SIZE_INSERT)))
    )

    # 知识图谱查询返回的最大节点数（防止返回太多节点导致前端卡顿）
    max_graph_nodes: int = field(
        default=get_env_value("MAX_GRAPH_NODES", DEFAULT_MAX_GRAPH_NODES, int)
    )
    """Maximum number of graph nodes to return in knowledge graph queries."""

    # 每个实体在图+向量库中保存的最大来源文本块 ID 数
    # 来源 ID 记录了"这个实体是从哪些文本块中提取出来的"
    max_source_ids_per_entity: int = field(
        default=get_env_value(
            "MAX_SOURCE_IDS_PER_ENTITY", DEFAULT_MAX_SOURCE_IDS_PER_ENTITY, int
        )
    )
    """Maximum number of source (chunk) ids in entity Grpah + VDB."""

    # 每个关系在图+向量库中保存的最大来源文本块 ID 数
    max_source_ids_per_relation: int = field(
        default=get_env_value(
            "MAX_SOURCE_IDS_PER_RELATION",
            DEFAULT_MAX_SOURCE_IDS_PER_RELATION,
            int,
        )
    )
    """Maximum number of source (chunk) ids in relation Graph + VDB."""

    # 来源 ID 达到上限时的处理策略：
    # - IGNORE_NEW: 忽略新的来源 ID（保留旧的）
    # - FIFO: 先入先出（删除最旧的，添加新的）
    source_ids_limit_method: str = field(
        default_factory=lambda: normalize_source_ids_limit_method(
            get_env_value(
                "SOURCE_IDS_LIMIT_METHOD",
                DEFAULT_SOURCE_IDS_LIMIT_METHOD,
                str,
            )
        )
    )
    """Strategy for enforcing source_id limits: IGNORE_NEW or FIFO."""

    # 实体/关系中存储的最大文件路径数（记录实体来自哪些文件）
    max_file_paths: int = field(
        default=get_env_value("MAX_FILE_PATHS", DEFAULT_MAX_FILE_PATHS, int)
    )
    """Maximum number of file paths to store in entity/relation file_path field."""

    # 文件路径超出限制时的占位符文本（如 "...and 3 more files"）
    file_path_more_placeholder: str = field(default=DEFAULT_FILE_PATH_MORE_PLACEHOLDER)
    """Placeholder text when file paths exceed max_file_paths limit."""

    # ==================== 附加参数（addon_params） ====================
    # 附加参数是一个灵活的字典，用于传递各种额外配置（如语言、分块器配置、实体类型等）

    # InitVar 表示这个参数只在 __init__ 时使用，不会成为实例属性
    addon_params: InitVar[dict[str, Any] | None] = None
    # 内部存储的可观察附加参数（修改时自动触发缓存刷新）
    _addon_params: ObservableAddonParams = field(
        default_factory=ObservableAddonParams,
        init=False,
        repr=False,
    )
    # 标记附加参数是否已修改（需要刷新缓存）
    _addon_params_dirty: bool = field(default=True, init=False, repr=False)
    # 缓存的实体提取提示词配置
    _entity_extraction_prompt_profile: dict[str, Any] = field(
        default_factory=get_default_entity_extraction_prompt_profile,
        init=False,
        repr=False,
    )
    # 缓存的 JSON 模式标志（用于检测配置是否变化）
    _cached_entity_extraction_use_json: bool | None = field(
        default=None,
        init=False,
        repr=False,
    )
    # 解析后的摘要语言（从 addon_params 中解析得到）
    _resolved_summary_language: str = field(
        default=DEFAULT_SUMMARY_LANGUAGE,
        init=False,
        repr=False,
    )

    # ==================== 存储管理配置 ====================

    # 已弃用：是否自动管理存储状态（现在必须手动调用 initialize_storages）
    # TODO: Deprecated (LightRAG will never initialize storage automatically on creation，and finalize should be call before destroying)
    auto_manage_storages_states: bool = field(default=False)
    """If True, lightrag will automatically calls initialize_storages and finalize_storages at the appropriate times."""

    # 余弦相似度阈值（向量检索时，相似度高于此值的结果才会被返回）
    cosine_better_than_threshold: float = field(
        default=float(os.getenv("COSINE_THRESHOLD", 0.2))
    )

    # Ollama 服务器信息配置（用于 Ollama 兼容 API）
    ollama_server_infos: Optional[OllamaServerInfos] = field(default=None)
    """Configuration for Ollama server information."""

    # 存储状态跟踪（NOT_CREATED → CREATED → INITIALIZED → FINALIZED）
    _storages_status: StoragesStatus = field(default=StoragesStatus.NOT_CREATED)

    def _mark_addon_params_dirty(self) -> None:
        self._addon_params_dirty = True

    def _replace_addon_params(
        self, addon_params: Mapping[str, Any] | None, *, mark_dirty: bool
    ) -> None:
        wrapped = ObservableAddonParams(
            normalize_addon_params(addon_params),
            on_change=self._mark_addon_params_dirty,
        )
        self._addon_params = wrapped
        if mark_dirty:
            self._mark_addon_params_dirty()

    def _get_addon_params(self) -> ObservableAddonParams:
        """Return the live addon_params store.

        Mutations on the returned instance trigger a cache refresh on the next
        _build_global_config() call. If the whole mapping is replaced via the
        setter, previously captured references point at the old instance and
        will no longer propagate changes — always re-read `rag.addon_params`
        after replacement rather than caching references.
        """
        return self._addon_params

    def _set_runtime_addon_params(self, addon_params: Mapping[str, Any] | None) -> None:
        self._replace_addon_params(addon_params, mark_dirty=True)
        self._apply_chunk_size_overlay()

    def _apply_chunk_size_overlay(self) -> None:
        """Reconcile chunk-size config across all four configuration tiers.

        Specificity-ordered precedence (high → low) per slot:

        1. ``addon_params['chunker']`` explicit (user-supplied dict that
           already carries the key).
        2. Strategy-specific env (``CHUNK_F_SIZE`` / ``CHUNK_R_SIZE`` /
           ``CHUNK_V_SIZE`` for per-strategy ``chunk_token_size``;
           ``CHUNK_F_OVERLAP_SIZE`` / ``CHUNK_R_OVERLAP_SIZE`` /
           ``CHUNK_P_OVERLAP_SIZE`` for overlap).  These are pre-filled into
           the strategy sub-dict by
           :func:`lightrag.parser.routing.default_chunker_config` when it
           builds the dict from scratch; for a *partial*
           ``addon_params['chunker']`` (which skips that builder) this overlay
           mirrors the size-env reads below so the env still applies.  Either
           way the slot is filled *only* when the env var is set.  No strategy
           env feeds the *top-level* ``chunk_token_size`` slot; that chain
           stays addon_params > legacy ctor > ``CHUNK_SIZE``.
        3. Legacy constructor field
           (``LightRAG(chunk_token_size=…, chunk_overlap_token_size=…)``).
           Strategy-agnostic; only fills slots that were not already set
           by tiers 1–2.
        4. Legacy env (``CHUNK_SIZE`` / ``CHUNK_OVERLAP_SIZE``) — final
           fallback.

        After this runs, ``self._addon_params['chunker']`` carries fully
        resolved values for every slot the pipeline needs, and the
        legacy ``self.chunk_token_size`` / ``self.chunk_overlap_token_size``
        instance fields are back-filled to ``int`` so downstream readers
        (e.g. ``process_single_document``'s
        ``chunk_opts.get("chunk_token_size") or self.chunk_token_size``
        fallback) keep working.
        """
        chunker_cfg = self._addon_params.get("chunker")
        if not isinstance(chunker_cfg, dict):
            chunker_cfg = {}
            self._addon_params["chunker"] = chunker_cfg

        # Top-level chunk_token_size — no strategy-specific env exists,
        # so the chain is: addon_params > legacy ctor > CHUNK_SIZE env.
        if "chunk_token_size" not in chunker_cfg:
            if self.chunk_token_size is not None:
                chunker_cfg["chunk_token_size"] = self.chunk_token_size
            else:
                chunker_cfg["chunk_token_size"] = int(os.getenv("CHUNK_SIZE", 1200))

        # Per-strategy chunk_overlap_token_size — strategy env (if set)
        # already lives in the sub-dict.  Slots still missing fall back
        # to the legacy ctor field, then CHUNK_OVERLAP_SIZE env.
        if self.chunk_overlap_token_size is not None:
            legacy_overlap_default = self.chunk_overlap_token_size
        else:
            legacy_overlap_default = int(os.getenv("CHUNK_OVERLAP_SIZE", 100))
        for strategy_key in (
            "fixed_token",
            "recursive_character",
            "paragraph_semantic",
        ):
            sub = chunker_cfg.get(strategy_key)
            if not isinstance(sub, dict):
                sub = {}
                chunker_cfg[strategy_key] = sub
            if "chunk_overlap_token_size" not in sub:
                sub["chunk_overlap_token_size"] = legacy_overlap_default

        # P-specific chunk_token_size backfill — P does NOT inherit the
        # top-level chunk_token_size (CHUNK_SIZE / legacy ctor) when
        # nothing more specific was set; paragraph-semantic merging
        # needs more headroom than the global default to keep related
        # paragraphs together.  ``default_chunker_config`` already
        # pre-fills this slot for the default-built chunker dict, but
        # when the caller hands us a partial ``addon_params['chunker']``
        # that lacks the slot (e.g. ``{"paragraph_semantic": {}}``)
        # ``normalize_addon_params`` does not re-run the defaults
        # builder — so this overlay is the last guard that ensures the
        # slot is always populated.  Precedence (high → low):
        # explicit ``addon_params`` > ``CHUNK_P_SIZE`` env >
        # ``DEFAULT_CHUNK_P_SIZE``.  ``setdefault`` preserves any
        # explicit value the caller did provide; the env read here
        # mirrors ``default_chunker_config`` so partial-addon-params
        # callers still pick up env overrides.
        p_size_raw = os.getenv("CHUNK_P_SIZE")
        chunker_cfg["paragraph_semantic"].setdefault(
            "chunk_token_size",
            int(p_size_raw) if p_size_raw is not None else DEFAULT_CHUNK_P_SIZE,
        )

        # Per-strategy F/R/V chunk_token_size from strategy env
        # (CHUNK_F_SIZE / CHUNK_R_SIZE / CHUNK_V_SIZE).  Same rationale as the
        # P backfill above: ``default_chunker_config`` seeds these when it
        # builds the chunker dict from scratch, but a partial
        # ``addon_params['chunker']`` skips that builder
        # (``normalize_addon_params`` only defaults the whole ``chunker`` key
        # when it is absent), so this overlay is the last guard.  Unlike P,
        # the slot is filled ONLY when the env is actually set — leaving it
        # absent otherwise so F/R/V inherit the top-level ``chunk_token_size``
        # at consumption time.  ``setdefault`` preserves an explicit
        # caller-supplied value (tier 1 wins over the env tier 2).
        for strategy_key, size_env in (
            ("fixed_token", "CHUNK_F_SIZE"),
            ("recursive_character", "CHUNK_R_SIZE"),
            ("semantic_vector", "CHUNK_V_SIZE"),
        ):
            size_raw = os.getenv(size_env)
            if size_raw is None:
                continue
            sub = chunker_cfg.get(strategy_key)
            if not isinstance(sub, dict):
                sub = {}
                chunker_cfg[strategy_key] = sub
            sub.setdefault("chunk_token_size", int(size_raw))

        # Back-fill legacy instance fields → always int afterwards.
        # Overlap mirrors the F-strategy resolved value, matching the
        # F-flavoured legacy ``self.chunk_overlap_token_size`` semantics
        # used by the legacy 6-arg ``chunking_func`` path.
        self.chunk_token_size = chunker_cfg["chunk_token_size"]
        self.chunk_overlap_token_size = chunker_cfg["fixed_token"][
            "chunk_overlap_token_size"
        ]

    def _refresh_addon_params_cache(self) -> None:
        summary_language = self._addon_params.get("language", DEFAULT_SUMMARY_LANGUAGE)
        if not isinstance(summary_language, str) or not summary_language.strip():
            summary_language = DEFAULT_SUMMARY_LANGUAGE
        self._resolved_summary_language = summary_language

        resolved_prompt_profile = resolve_entity_extraction_prompt_profile(
            self._addon_params,
            self.entity_extraction_use_json,
        )
        self._entity_extraction_prompt_profile = (
            validate_entity_extraction_prompt_profile_for_mode(
                resolved_prompt_profile,
                self.entity_extraction_use_json,
                self._addon_params.get("entity_type_prompt_file"),
            )
        )
        self._cached_entity_extraction_use_json = self.entity_extraction_use_json
        self._addon_params_dirty = False

    def _ensure_addon_params_cache(self) -> None:
        if (
            not self._addon_params_dirty
            and self._cached_entity_extraction_use_json
            == self.entity_extraction_use_json
        ):
            return
        self._refresh_addon_params_cache()

    def _build_global_config(self) -> dict[str, Any]:
        self._ensure_addon_params_cache()
        global_config = asdict(self)
        global_config.pop("_addon_params", None)
        global_config.pop("_addon_params_dirty", None)
        global_config.pop("_cached_entity_extraction_use_json", None)
        global_config["addon_params"] = dict(self._addon_params)
        # Inject runtime per-role wrapped LLM funcs (callable; not part of asdict
        # because they live in the private _role_llm_states map). The first
        # _build_global_config() call from __post_init__ runs before the role
        # state is built, so fall back to an empty dict in that case.
        states = getattr(self, "_role_llm_states", None) or {}
        global_config["role_llm_funcs"] = {
            spec.name: states[spec.name].wrapped if spec.name in states else None
            for spec in ROLES
        }
        global_config["llm_cache_identities"] = {
            spec.name: self._build_role_llm_cache_identity(
                spec.name, states.get(spec.name)
            )
            for spec in ROLES
        }
        return global_config

    def _build_role_llm_cache_identity(
        self, role: str, state: _RoleLLMState | None
    ) -> dict[str, Any]:
        # `state` is None during the first _build_global_config() call from
        # __post_init__ — role builders have not run yet, so metadata is empty
        # and we fall back to self.llm_model_name. Once roles are initialized
        # or aupdate_llm_role_config() runs, metadata always carries `model`.
        metadata = state.metadata if state is not None else {}
        return {
            "role": role,
            "binding": metadata.get("binding"),
            "model": metadata.get("model") or self.llm_model_name,
            "host": metadata.get("host"),
        }

    def __post_init__(self, addon_params: dict[str, Any] | None):
        """初始化后钩子 - 在 dataclass 自动生成 __init__ 之后自动调用。

        【什么是 __post_init__？】
        dataclass 会自动生成 __init__ 方法，但有时我们需要在初始化完成后
        执行额外的设置逻辑。__post_init__ 就是为此设计的钩子方法。

        这个方法负责：
        1. 验证配置参数的合法性
        2. 初始化分词器
        3. 设置存储后端类
        4. 创建所有存储实例
        5. 配置 LLM 角色包装器
        """
        # 延迟导入（避免循环导入问题）
        from lightrag.kg.shared_storage import (
            initialize_share_data,
        )

        # 快速失败检查：如果用户设置了已弃用的 ENTITY_TYPES 环境变量，立即报错
        # 并提示用户使用新的配置方式
        if os.getenv("ENTITY_TYPES") is not None:
            raise SystemExit(
                "ERROR: ENTITY_TYPES environment variable is no longer supported. "
                "Please customize entity type guidance through the prompt template instead. "
                "Set addon_params={'entity_types_guidance': '...'} or replace the prompt template."
            )

        # 设置附加参数（规范化并包装为可观察对象）
        self._replace_addon_params(addon_params, mark_dirty=False)
        # 应用分块大小配置覆盖（协调多层配置的优先级）
        self._apply_chunk_size_overlay()
        # 刷新附加参数缓存（解析语言、提示词配置等）
        self._refresh_addon_params_cache()

        # 处理已弃用的参数：如果用户传入了 log_level 或 log_file_path，发出警告
        if self.log_level is not None:
            warnings.warn(
                "WARNING: log_level parameter is deprecated, use setup_logger in utils.py instead",
                UserWarning,
                stacklevel=2,
            )
        if self.log_file_path is not None:
            warnings.warn(
                "WARNING: log_file_path parameter is deprecated, use setup_logger in utils.py instead",
                UserWarning,
                stacklevel=2,
            )

        # 删除已弃用的属性，防止用户继续使用它们
        if hasattr(self, "log_level"):
            delattr(self, "log_level")
        if hasattr(self, "log_file_path"):
            delattr(self, "log_file_path")

        # 初始化共享数据（全局命名空间数据、锁等）
        initialize_share_data()

        # 如果工作目录不存在，则创建它
        if not os.path.exists(self.working_dir):
            logger.info(f"Creating working directory {self.working_dir}")
            os.makedirs(self.working_dir)

        # 验证存储实现的兼容性和环境变量配置
        # 检查用户配置的存储后端名称是否合法，以及所需的环境变量是否已设置
        storage_configs = [
            ("KV_STORAGE", self.kv_storage),
            ("VECTOR_STORAGE", self.vector_storage),
            ("GRAPH_STORAGE", self.graph_storage),
            ("DOC_STATUS_STORAGE", self.doc_status_storage),
        ]

        for storage_type, storage_name in storage_configs:
            # 验证存储实现名称是否合法（如 "JsonKVStorage" 是否是有效的 KV 存储）
            verify_storage_implementation(storage_type, storage_name)
            # 检查该存储后端所需的环境变量是否已配置（如数据库连接串）
            check_storage_env_vars(storage_name)

        # 确保向量数据库配置包含必需的余弦相似度阈值字段
        self.vector_db_storage_cls_kwargs = {
            "cosine_better_than_threshold": self.cosine_better_than_threshold,
            **self.vector_db_storage_cls_kwargs,
        }

        # 初始化分词器：如果用户没有提供自定义分词器，则根据模型名创建默认的 Tiktoken 分词器
        if self.tokenizer is None:
            if self.tiktoken_model_name:
                self.tokenizer = TiktokenTokenizer(self.tiktoken_model_name)
            else:
                self.tokenizer = TiktokenTokenizer()

        # 初始化 Ollama 服务器信息（如果未提供）
        if self.ollama_server_infos is None:
            self.ollama_server_infos = OllamaServerInfos()

        # 验证配置参数的合理性，不合理时发出警告
        if self.force_llm_summary_on_merge < 3:
            logger.warning(
                f"force_llm_summary_on_merge should be at least 3, got {self.force_llm_summary_on_merge}"
            )
        if self.summary_context_size > self.max_total_tokens:
            logger.warning(
                f"summary_context_size({self.summary_context_size}) should no greater than max_total_tokens({self.max_total_tokens})"
            )
        if self.summary_length_recommended > self.summary_max_tokens:
            logger.warning(
                f"max_total_tokens({self.summary_max_tokens}) should greater than summary_length_recommended({self.summary_length_recommended})"
            )

        # 如果配置了重排序函数，用优先级限流装饰器包装它
        # 【什么是装饰器？】
        # 装饰器是一个"包装"函数的函数，在不修改原函数代码的情况下添加额外功能。
        # 这里给重排序函数添加了"并发数限制"和"超时控制"功能。
        if self.rerank_model_func is not None:
            self.rerank_model_func = priority_limit_async_func_call(
                self.rerank_model_max_async,
                llm_timeout=self.default_rerank_timeout,
                queue_name="Rerank func",
                concurrency_group="rerank",
            )(self.rerank_model_func)

        # ===== 初始化嵌入函数 =====
        # 第一步：在应用限流装饰器之前，先保存原始的嵌入函数和 max_token_size
        original_embedding_func = self.embedding_func
        embedding_max_token_size = None
        if self.embedding_func and hasattr(self.embedding_func, "max_token_size"):
            embedding_max_token_size = self.embedding_func.max_token_size
            logger.debug(
                f"Captured embedding max_token_size: {embedding_max_token_size}"
            )
        self.embedding_token_limit = embedding_max_token_size

        # 构建全局配置字典（包含所有配置参数，传递给各个存储实例）
        global_config = self._build_global_config()
        # 恢复原始的 EmbeddingFunc 对象（asdict 会把它转成普通字典，需要还原）
        global_config["embedding_func"] = original_embedding_func

        # 在调试日志中打印所有配置参数
        _print_config = ",\n  ".join([f"{k} = {v}" for k, v in global_config.items()])
        logger.debug(f"LightRAG init with param:\n  {_print_config}\n")

        # 第二步：给嵌入函数应用优先级限流装饰器
        # 创建一个新的 EmbeddingFunc 实例（不修改调用者的原始对象）
        # 这样同一个 EmbeddingFunc 可以被多个 LightRAG 实例复用而不会互相影响
        if self.embedding_func is not None:
            wrapped_func = priority_limit_async_func_call(
                self.embedding_func_max_async,
                llm_timeout=self.default_embedding_timeout,
                queue_name="Embedding func",
                concurrency_group="embedding",
            )(self.embedding_func.func)
            # 使用 dataclasses.replace() 创建新实例，保持原始对象不变
            self.embedding_func = replace(self.embedding_func, func=wrapped_func)

        # ===== 初始化所有存储后端类 =====
        # 根据配置名称获取对应的存储类（工厂模式）
        self.key_string_value_json_storage_cls: type[BaseKVStorage] = get_storage_class(
            self.kv_storage
        )  # type: ignore
        self.vector_db_storage_cls: type[BaseVectorStorage] = get_storage_class(
            self.vector_storage
        )  # type: ignore
        self.graph_storage_cls: type[BaseGraphStorage] = get_storage_class(
            self.graph_storage
        )  # type: ignore
        # 使用 partial 预填充 global_config 参数，简化后续创建实例时的参数传递
        self.key_string_value_json_storage_cls = partial(  # type: ignore
            self.key_string_value_json_storage_cls, global_config=global_config
        )
        self.vector_db_storage_cls = partial(  # type: ignore
            self.vector_db_storage_cls, global_config=global_config
        )
        self.graph_storage_cls = partial(  # type: ignore
            self.graph_storage_cls, global_config=global_config
        )

        # 初始化文档状态存储类
        self.doc_status_storage_cls = get_storage_class(self.doc_status_storage)

        # ===== 创建各个存储实例 =====
        # 每个存储实例负责存储不同类型的数据：

        # LLM 响应缓存 - 存储 LLM 的回复，避免相同问题重复调用
        self.llm_response_cache: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_LLM_RESPONSE_CACHE,
            workspace=self.workspace,
            global_config=global_config,
            embedding_func=self.embedding_func,
        )

        # 文本块存储 - 存储文档被切分后的各个文本块
        self.text_chunks: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_TEXT_CHUNKS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        # 全文档存储 - 存储原始文档的完整内容
        self.full_docs: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_FULL_DOCS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        # 实体全量存储 - 存储所有提取出的实体的完整信息（名称、类型、描述等）
        self.full_entities: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_FULL_ENTITIES,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        # 关系全量存储 - 存储所有提取出的关系的完整信息（源实体、目标实体、描述等）
        self.full_relations: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_FULL_RELATIONS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        # 实体-文本块关联存储 - 记录每个实体与哪些文本块相关
        self.entity_chunks: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_ENTITY_CHUNKS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        # 关系-文本块关联存储 - 记录每个关系与哪些文本块相关
        self.relation_chunks: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_RELATION_CHUNKS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        # 知识图谱存储 - 存储实体和关系组成的图结构（节点和边）
        self.chunk_entity_relation_graph: BaseGraphStorage = self.graph_storage_cls(  # type: ignore
            namespace=NameSpace.GRAPH_STORE_CHUNK_ENTITY_RELATION,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        # 实体向量数据库 - 存储实体的嵌入向量，用于语义搜索实体
        # meta_fields 指定向量记录中附带的元数据字段
        self.entities_vdb: BaseVectorStorage = self.vector_db_storage_cls(  # type: ignore
            namespace=NameSpace.VECTOR_STORE_ENTITIES,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
            meta_fields={"entity_name", "source_id", "content", "file_path"},
        )
        # 关系向量数据库 - 存储关系的嵌入向量，用于语义搜索关系
        self.relationships_vdb: BaseVectorStorage = self.vector_db_storage_cls(  # type: ignore
            namespace=NameSpace.VECTOR_STORE_RELATIONSHIPS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
            meta_fields={"src_id", "tgt_id", "source_id", "content", "file_path"},
        )
        # 文本块向量数据库 - 存储文本块的嵌入向量，用于 naive 模式的直接向量检索
        self.chunks_vdb: BaseVectorStorage = self.vector_db_storage_cls(  # type: ignore
            namespace=NameSpace.VECTOR_STORE_CHUNKS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
            meta_fields={"full_doc_id", "content", "file_path"},
        )

        # 文档状态存储 - 跟踪每个文档的处理进度（PENDING/PROCESSING/PROCESSED/FAILED）
        self.doc_status: DocStatusStorage = self.doc_status_storage_cls(
            namespace=NameSpace.DOC_STATUS,
            workspace=self.workspace,
            global_config=global_config,
            embedding_func=None,
        )

        # ===== 初始化 LLM 角色包装器 =====
        # 每个角色（如 extract、query、summary）有独立的并发队列，
        # 这样不同任务的 LLM 调用不会互相阻塞。
        # 基础的 self.llm_model_func 故意不加限流，因为所有调用都通过角色包装器进行。
        base_llm_func = self.llm_model_func
        if base_llm_func is None:
            raise ValueError("llm_model_func must be provided")

        self._llm_role_builder = None
        self._retired_llm_queue_cleanup_tasks: set[asyncio.Task] = set()

        # The event loop this instance's storages bind to (set in
        # initialize_storages). Kept off the dataclass fields so asdict() in
        # _build_global_config() never tries to (deep)copy a live loop — that
        # raises TypeError on Python 3.14. _run_sync uses it only as a reference
        # for the cross-loop guard.
        self._owning_loop: Optional[asyncio.AbstractEventLoop] = None

        user_role_configs = self.role_llm_configs or {}
        if not isinstance(user_role_configs, Mapping):
            raise TypeError(
                "role_llm_configs must be a Mapping or None, got "
                f"{type(user_role_configs).__name__}"
            )
        unknown_roles = [role for role in user_role_configs if role not in ROLE_NAMES]
        if unknown_roles:
            valid_roles = ", ".join(sorted(ROLE_NAMES))
            unknown = ", ".join(repr(role) for role in unknown_roles)
            raise ValueError(
                f"Unknown role_llm_configs key(s): {unknown}. "
                f"Valid roles are: {valid_roles}"
            )

        # 为每个角色创建 LLM 状态对象（包含原始函数、参数、并发限制等）
        self._role_llm_states: dict[str, _RoleLLMState] = {}
        for spec in ROLES:
            # 获取用户对该角色的自定义配置
            override = user_role_configs.get(spec.name)
            if override is None:
                cfg = RoleLLMConfig()  # 没有自定义配置，使用默认值
            elif isinstance(override, RoleLLMConfig):
                cfg = override  # 直接使用 RoleLLMConfig 对象
            elif isinstance(override, Mapping):
                cfg = RoleLLMConfig(**dict(override))  # 从字典创建配置
            else:
                raise TypeError(
                    f"role_llm_configs[{spec.name!r}] must be RoleLLMConfig or "
                    f"a dict, got {type(override).__name__}"
                )

            # 确定该角色的最大并发数（优先用配置值，否则从环境变量读取）
            max_async = cfg.max_async
            if max_async is None:
                max_async = _optional_env_int(f"{spec.env_prefix}_MAX_ASYNC_LLM")

            # 处理元数据（如模型名、绑定信息等）
            metadata = {}
            if cfg.metadata is not None:
                if not isinstance(cfg.metadata, Mapping):
                    raise TypeError(
                        f"role_llm_configs[{spec.name!r}].metadata must be a "
                        f"Mapping or None, got {type(cfg.metadata).__name__}"
                    )
                metadata = deepcopy(dict(cfg.metadata))

            # 创建角色状态对象：如果角色没有自定义函数，则使用基础 LLM 函数
            self._role_llm_states[spec.name] = _RoleLLMState(
                raw_func=cfg.func or base_llm_func,
                kwargs=cfg.kwargs,
                max_async=max_async,
                timeout=cfg.timeout,
                metadata=metadata,
            )

        # 重建所有角色的 LLM 包装函数（应用限流装饰器）
        self._rebuild_role_llm_funcs()
        # 在日志中记录角色配置信息
        self._log_llm_role_config("initialized")

        # 标记存储状态为 CREATED（已创建但未初始化）
        self._storages_status = StoragesStatus.CREATED

    async def initialize_storages(self):
        """初始化所有存储后端 - 必须在使用 LightRAG 之前调用！

        【重要】这是使用 LightRAG 的关键步骤：
        ```python
        rag = LightRAG(...)
        await rag.initialize_storages()  # 必须调用！
        await rag.ainsert("...")         # 然后才能使用
        ```

        这个方法会：
        1. 记录当前事件循环（用于后续的跨循环检测）
        2. 设置默认工作空间
        3. 初始化管道状态
        4. 逐个初始化所有存储实例（连接数据库、创建表等）
        """
        if self._storages_status == StoragesStatus.CREATED:
            # 记录当前事件循环，用于同步包装器的跨循环检测
            self._owning_loop = asyncio.get_running_loop()

            # 设置默认工作空间（第一个初始化的实例的 workspace 成为默认值）
            # 这样后续的命名空间操作可以不指定 workspace（向后兼容）
            default_workspace = get_default_workspace()
            if default_workspace is None:
                set_default_workspace(self.workspace)
            elif default_workspace != self.workspace:
                logger.info(
                    f"Creating LightRAG instance with workspace='{self.workspace}' "
                    f"while default workspace is set to '{default_workspace}'"
                )

            # 自动初始化该工作空间的管道状态（用于跟踪文档处理进度）
            from lightrag.kg.shared_storage import initialize_pipeline_status

            await initialize_pipeline_status(workspace=self.workspace)

            # 逐个初始化所有存储实例（连接数据库、创建表/集合、加载索引等）
            # 注意：必须逐个初始化而不能并行，以防止死锁
            for storage in (
                self.full_docs,           # 全文档存储
                self.text_chunks,         # 文本块存储
                self.full_entities,       # 实体存储
                self.full_relations,      # 关系存储
                self.entity_chunks,       # 实体-块关联
                self.relation_chunks,     # 关系-块关联
                self.entities_vdb,        # 实体向量库
                self.relationships_vdb,   # 关系向量库
                self.chunks_vdb,          # 文本块向量库
                self.chunk_entity_relation_graph,  # 知识图谱
                self.llm_response_cache,  # LLM 缓存
                self.doc_status,          # 文档状态
            ):
                if storage:
                    await storage.initialize()

            # 标记所有存储已初始化完成
            self._storages_status = StoragesStatus.INITIALIZED
            logger.debug("All storage types initialized")

    async def finalize_storages(self):
        """关闭所有存储连接 - 在程序结束前调用，确保数据全部写入磁盘。

        类似于关闭数据库连接、保存文件等操作。
        每个存储单独关闭，确保一个失败不会影响其他的关闭。
        """
        if self._storages_status == StoragesStatus.INITIALIZED:
            storages = [
                ("full_docs", self.full_docs),
                ("text_chunks", self.text_chunks),
                ("full_entities", self.full_entities),
                ("full_relations", self.full_relations),
                ("entity_chunks", self.entity_chunks),
                ("relation_chunks", self.relation_chunks),
                ("entities_vdb", self.entities_vdb),
                ("relationships_vdb", self.relationships_vdb),
                ("chunks_vdb", self.chunks_vdb),
                ("chunk_entity_relation_graph", self.chunk_entity_relation_graph),
                ("llm_response_cache", self.llm_response_cache),
                ("doc_status", self.doc_status),
            ]

            # Finalize each storage individually to ensure one failure doesn't prevent others from closing
            successful_finalizations = []
            failed_finalizations = []

            for storage_name, storage in storages:
                if storage:
                    try:
                        await storage.finalize()
                        successful_finalizations.append(storage_name)
                        logger.debug(f"Successfully finalized {storage_name}")
                    except Exception as e:
                        error_msg = f"Failed to finalize {storage_name}: {e}"
                        logger.error(error_msg)
                        failed_finalizations.append(storage_name)

            # Log summary of finalization results
            if successful_finalizations:
                logger.info(
                    f"Successfully finalized {len(successful_finalizations)} storages"
                )

            if failed_finalizations:
                logger.error(
                    f"Failed to finalize {len(failed_finalizations)} storages: {', '.join(failed_finalizations)}"
                )
            else:
                logger.debug("All storages finalized successfully")

            self._storages_status = StoragesStatus.FINALIZED

    # ==================== 知识图谱查询方法 ====================

    async def get_graph_labels(self):
        """获取知识图谱中所有节点的标签（实体名称列表）"""
        text = await self.chunk_entity_relation_graph.get_all_labels()
        return text

    async def get_knowledge_graph(
        self,
        node_label: str,
        max_depth: int = 3,
        max_nodes: int = None,
    ) -> KnowledgeGraph:
        """获取指定实体的知识图谱子图（用于前端可视化展示）

        参数:
            node_label: 起始实体名称（从哪个节点开始探索）
            max_depth: 最大探索深度（从起始节点向外扩展几层）
            max_nodes: 最大返回节点数（防止图太大）

        返回:
            KnowledgeGraph: 包含节点和边的知识图谱数据
        """
        # 如果没有指定 max_nodes，使用配置中的默认值
        if max_nodes is None:
            max_nodes = self.max_graph_nodes
        else:
            # 确保不超过配置的最大值
            max_nodes = min(max_nodes, self.max_graph_nodes)

        return await self.chunk_entity_relation_graph.get_knowledge_graph(
            node_label, max_depth, max_nodes
        )

    # ==================== 文档插入方法 ====================

    def insert(
        self,
        input: str | list[str],
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        ids: str | list[str] | None = None,
        file_paths: str | list[str] | None = None,
        track_id: str | None = None,
    ) -> str:
        """同步版文档插入 - 将文档插入到知识图谱中（同步版本，适合简单脚本）

        【工作流程】
        1. 将文档切分成小块（chunk）
        2. 对每个块调用 LLM 提取实体和关系
        3. 将实体和关系存入知识图谱
        4. 将文本块的向量存入向量数据库

        参数:
            input: 单个文档字符串或文档字符串列表
            split_by_character: 按指定字符切分（如 "\n\n" 按段落切分）
            split_by_character_only: 是否仅按指定字符切分（不再按 token 数二次切分）
            ids: 文档 ID（不提供则自动生成 MD5 哈希）
            file_paths: 文件路径（用于引用源）
            track_id: 跟踪 ID（用于监控处理进度）

        返回:
            str: 跟踪 ID，可用于查询处理状态
        """
        return _run_sync(
            lambda: self.ainsert(
                input,
                split_by_character,
                split_by_character_only,
                ids,
                file_paths,
                track_id,
            ),
            sync_name="insert",
            async_name="ainsert",
            owning_loop=self._owning_loop,
        )

    async def ainsert(
        self,
        input: str | list[str],
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        ids: str | list[str] | None = None,
        file_paths: str | list[str] | None = None,
        track_id: str | None = None,
    ) -> str:
        """异步文档插入 - LightRAG 的核心文档录入方法（推荐使用）

        【完整处理流程】
        1. 生成跟踪 ID（用于监控进度）
        2. 解析分块配置（确定如何切分文档）
        3. 将文档加入处理队列（apipeline_enqueue_documents）
        4. 启动管道处理（apipeline_process_enqueue_documents）：
           a. 将文档切分成小块
           b. 对每个块调用 LLM 提取实体和关系
           c. 将实体/关系存入知识图谱
           d. 将文本块向量化存入向量数据库

        【注意】这个方法始终使用固定 token 分块策略（F 策略）。
        如需使用其他分块策略（R/V/P），请直接调用
        apipeline_enqueue_documents + apipeline_process_enqueue_documents。

        参数:
            input: 单个文档字符串或文档字符串列表
            split_by_character: 按指定字符切分（如 "\n\n" 按段落）
            split_by_character_only: 是否仅按字符切分（不再按 token 二次切分）
            ids: 文档 ID 列表（不提供则自动生成 MD5 哈希）
            file_paths: 文件路径列表（用于引用源）
            track_id: 跟踪 ID（用于监控处理进度）

        返回:
            str: 跟踪 ID
        """
        # 如果没有提供跟踪 ID，自动生成一个
        if track_id is None:
            track_id = generate_track_id("insert")

        # 解析分块配置：将 F 策略的运行时参数（split_by_character 等）
        # 转换为 chunk_options 快照，作为每个文档的独立配置
        from lightrag.parser.routing import resolve_chunk_options

        chunk_opts = resolve_chunk_options(
            self.addon_params,
            split_by_character=split_by_character,
            split_by_character_only=split_by_character_only,
        )
        # 第一步：将文档加入处理队列（去重、生成 ID、写入 doc_status）
        await self.apipeline_enqueue_documents(
            input,
            ids,
            file_paths,
            track_id,
            chunk_options=chunk_opts,
        )
        # 第二步：启动管道处理（分块、提取实体、构建图谱）
        await self.apipeline_process_enqueue_documents()

        return track_id

    # TODO: deprecated, use insert instead
    def insert_custom_chunks(
        self,
        full_text: str,
        text_chunks: list[str],
        doc_id: str | list[str] | None = None,
    ) -> None:
        _run_sync(
            lambda: self.ainsert_custom_chunks(full_text, text_chunks, doc_id),
            sync_name="insert_custom_chunks",
            async_name="ainsert_custom_chunks",
            owning_loop=self._owning_loop,
        )

    # TODO: deprecated, use ainsert instead
    async def ainsert_custom_chunks(
        self, full_text: str, text_chunks: list[str], doc_id: str | None = None
    ) -> None:
        update_storage = False
        try:
            # Clean input texts
            full_text = sanitize_text_for_encoding(full_text)
            text_chunks = [sanitize_text_for_encoding(chunk) for chunk in text_chunks]
            file_path = normalize_document_file_path("")

            # Process cleaned texts
            if doc_id is None:
                doc_key = compute_mdhash_id(full_text, prefix="doc-")
            else:
                doc_key = doc_id
            new_docs = {doc_key: {"content": full_text, "file_path": file_path}}

            _add_doc_keys = await self.full_docs.filter_keys({doc_key})
            new_docs = {k: v for k, v in new_docs.items() if k in _add_doc_keys}
            if not len(new_docs):
                logger.warning("This document is already in the storage.")
                return

            update_storage = True
            logger.info(f"Inserting {len(new_docs)} docs")

            inserting_chunks: dict[str, Any] = {}
            for index, chunk_text in enumerate(text_chunks):
                chunk_key = compute_mdhash_id(chunk_text, prefix="chunk-")
                tokens = len(self.tokenizer.encode(chunk_text))
                inserting_chunks[chunk_key] = {
                    "content": chunk_text,
                    "full_doc_id": doc_key,
                    "tokens": tokens,
                    "chunk_order_index": index,
                    "file_path": file_path,
                }

            doc_ids = set(inserting_chunks.keys())
            add_chunk_keys = await self.text_chunks.filter_keys(doc_ids)
            inserting_chunks = {
                k: v for k, v in inserting_chunks.items() if k in add_chunk_keys
            }
            if not len(inserting_chunks):
                logger.warning("All chunks are already in the storage.")
                return

            tasks = [
                self.chunks_vdb.upsert(inserting_chunks),
                self._process_extract_entities(inserting_chunks),
                self.full_docs.upsert(new_docs),
                self.text_chunks.upsert(inserting_chunks),
            ]
            await asyncio.gather(*tasks)

        finally:
            if update_storage:
                await self._insert_done_with_cleanup()

    async def _process_extract_entities(
        self, chunk: dict[str, Any], pipeline_status=None, pipeline_status_lock=None
    ) -> list:
        try:
            chunk_results = await extract_entities(
                chunk,
                global_config=self._build_global_config(),
                pipeline_status=pipeline_status,
                pipeline_status_lock=pipeline_status_lock,
                llm_response_cache=self.llm_response_cache,
                text_chunks_storage=self.text_chunks,
            )
            return chunk_results
        except Exception as e:
            error_msg = f"Failed to extract entities and relationships: {str(e)}"
            logger.error(error_msg)
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = error_msg
                pipeline_status["history_messages"].append(error_msg)
            raise e

    def _index_storages(self) -> list:
        """All storages flushed together by index_done_callback / abort."""
        return [
            storage_inst
            for storage_inst in [
                self.full_docs,
                self.doc_status,
                self.text_chunks,
                self.full_entities,
                self.full_relations,
                self.entity_chunks,
                self.relation_chunks,
                self.llm_response_cache,
                self.entities_vdb,
                self.relationships_vdb,
                self.chunks_vdb,
                self.chunk_entity_relation_graph,
            ]
            if storage_inst is not None
        ]

    async def _discard_pending_index_ops(
        self, *, skip_enqueue_owned: bool = True
    ) -> None:
        """Drop not-yet-flushed buffers on an aborting batch.

        Called when a batch aborts on an internal storage error. Each
        still-buffered KG/vector record belongs to a document that will be
        marked FAILED and fully reprocessed, so dropping the shared cross-file
        buffers is safe and stops the poisoned/stale records from being
        re-flushed by remaining in-flight documents or carried into the next
        batch.

        ``skip_enqueue_owned`` controls whether ``full_docs`` / ``doc_status``
        are cleared:

        * ``True`` (the file pipeline) — skip them. They are written by the
          concurrent ``apipeline_enqueue_documents`` path (under
          ``enqueue_serialize_lock``, which this cleanup does not hold), as
          ``full_docs.upsert -> index_done_callback -> doc_status.upsert``.
          Clearing ``full_docs``'s buffer in the window between an in-flight
          upload's upsert and its flush would drop the document body while the
          PENDING ``doc_status`` row still gets written, leaving an accepted
          document with no content. Those writes self-flush immediately, so
          skipping them discards nothing processing-owned.
        * ``False`` (direct, non-pipeline callers like ``ainsert_custom_chunks``
          via ``_insert_done_with_cleanup``) — clear them too. There is no
          concurrent-enqueue contract for these callers, and a permanent
          ``full_docs`` bulk failure (e.g. OpenSearch KV) must be cleared or it
          stays buffered and every later ``_insert_done()`` replays the same
          poisoned record. ``doc_status`` is immediate-write (no buffered
          backend overrides ``drop_pending_index_ops``), so dropping it is a
          no-op; only ``full_docs`` is meaningfully cleared. (Edge: a direct
          insert racing a concurrent enqueue mid-window could still drop that
          enqueue's in-flight body, but per-item backends only retain the
          failed item and the enqueue race is a pipeline-only concern.)

        The LLM response cache gets a final flush *before* its buffer is
        dropped, because — unlike regenerable KG data — re-running LLM calls
        is expensive, so cached results must be persisted maximally:

        * When the abort was NOT caused by the cache, the cache backend is
          healthy and this flush commits every still-buffered entry, leaving
          the buffer empty so the subsequent drop discards nothing persistable.
        * When a poisoned cache item is itself the abort cause (OpenSearch now
          raises on non-retryable bulk failures), the flush persists the
          writable entries (per-item backends pop successes) while the
          un-writable item stays buffered and the drop then clears it — so a
          bad cache entry cannot re-flush and re-abort every subsequent batch
          and wedge the pipeline.

        Backends that materialize writes in memory and only persist on a
        later save (FAISS / Nano) discard just the pending buffer here and do
        NOT roll back already-materialized-but-unsaved writes: the FAILED
        documents are reprocessed idempotently, so the rollback would be
        non-load-bearing and inconsistent with the server-backed backends
        (see those backends' ``drop_pending_index_ops`` docstrings).

        Best-effort throughout: a flush/clear failure is logged, not raised,
        so cleanup never masks the original abort cause.
        """
        for storage_inst in self._index_storages():
            if skip_enqueue_owned and (
                storage_inst is self.full_docs or storage_inst is self.doc_status
            ):
                # enqueue-owned (see docstring): skipped for the file pipeline
                # to avoid racing a concurrent enqueue; direct callers pass
                # skip_enqueue_owned=False so a poisoned full_docs op is cleared.
                continue
            if storage_inst is self.llm_response_cache:
                # Persist what can still be written, then fall through to drop
                # whatever could not (a poisoned item) so it cannot wedge the
                # next batch.
                try:
                    await cast(StorageNameSpace, storage_inst).index_done_callback()
                except Exception as e:
                    logger.error(f"Failed to persist LLM cache on abort: {e}")
            try:
                await cast(StorageNameSpace, storage_inst).drop_pending_index_ops()
            except Exception as e:
                logger.error(
                    f"Failed to discard pending ops on "
                    f"{type(storage_inst).__name__}: {e}"
                )

    # async def: 声明一个"异步函数"。异步函数在调用时不会立即执行，而是返回一个协程对象，需要配合 await 使用。
    # self: 代表类实例对象本身（类似于其他语言的 this）。
    # pipeline_status: 用于跟踪处理管道状态的字典，这里是可选参数，默认为 None。
    # pipeline_status_lock: 异步锁，用于在多线程/多协程并发写入 pipeline_status 时，确保数据安全。
    async def _insert_done(
        self, pipeline_status=None, pipeline_status_lock=None
    ) -> None:
        # self._index_storages() 获取当前所有需要刷写/持久化到磁盘的存储后端实例列表（如向量库、图数据库等）。
        storages = self._index_storages()

        # 定义一个内部异步函数，用于持久化单个存储实例。
        async def _flush_one(storage_inst) -> None:
            # try-except: 异常捕获块。如果在 try 范围内的代码运行报错，程序不会崩溃，而是跳转到 except 块执行错误处理。
            try:
                # cast: 类型转换工具（仅在静态检查时有用），将 storage_inst 声明为 StorageNameSpace 类型。
                # await: 等待异步操作 index_done_callback 执行完毕，该回调会将缓存中的数据真正写入硬盘或外部数据库。
                await cast(StorageNameSpace, storage_inst).index_done_callback()
            except Exception as e:
                # getattr: 获取对象属性。如果 storage_inst 包含 final_namespace 属性就获取它，否则尝试获取 namespace，如果都没有则返回空字符串。
                namespace = getattr(storage_inst, "final_namespace", None) or getattr(
                    storage_inst, "namespace", ""
                )
                # raise: 主动抛出异常。这里抛出自定义的 IndexFlushError 错误，带有驱动类名、命名空间和原始异常 e。
                raise IndexFlushError(type(storage_inst).__name__, namespace, e) from e

        # asyncio.gather: 并发执行多个异步任务。
        # *[_flush_one(inst) for inst in storages]: 使用列表推导式为每一个存储后端生成一个刷写协程，并用 * 拆包传给 gather。
        # return_exceptions=True: 当某个协程报错时，gather 不会立即中断，而是收集错误并继续运行其他协程，最后把错误作为结果返回。
        results = await asyncio.gather(
            *[_flush_one(inst) for inst in storages], return_exceptions=True
        )
        # 筛选出返回结果中属于异常（BaseException）的错误，存入 errors 列表。
        errors = [r for r in results if isinstance(r, BaseException)]
        # if errors: 如果 errors 列表不为空（即至少有一个存储刷写失败）。
        if errors:
            # 遍历所有收集到的错误。
            for exc in errors:
                # 如果是 asyncio 协作式取消异常（例如用户手动中断了任务），直接重新抛出它，而不是当作刷写失败。
                if isinstance(exc, asyncio.CancelledError):
                    raise exc
            # 如果有多个错误，将除第一个以外的其余错误记录到日志中。
            for extra in errors[1:]:
                logger.error(f"Additional index flush failure: {extra}")
            # 抛出 errors 列表中的第一个错误，通知调用者刷写失败。
            raise errors[0]

        # 准备一条日志信息，表示内存数据库已成功持久化到磁盘。
        log_message = "In memory DB persist to disk"
        # 记录信息日志。
        logger.info(log_message)

        # 如果传入了状态字典和异步锁，则将该消息写入状态，用于前端或日志中展示。
        if pipeline_status is not None and pipeline_status_lock is not None:
            # async with: 异步上下文管理器。获取锁，在 block 块结束时自动释放锁。防止多个协程同时修改导致数据错乱。
            async with pipeline_status_lock:
                # 记录最新的状态消息。
                pipeline_status["latest_message"] = log_message
                # 将消息追加到历史消息列表中。
                pipeline_status["history_messages"].append(log_message)

    # 声明另一个异步函数，带清理的插入完成操作。
    async def _insert_done_with_cleanup(self) -> None:
        """``_insert_done`` for UPSERT-oriented direct (non-pipeline) callers,
        discarding the pending buffers on a flush failure.

        The file pipeline aborts and calls ``_discard_pending_index_ops()``
        centrally, but direct insert callers (custom KG / chunks insert) have
        no such cleanup. Without it, a permanent flush failure leaves the
        poisoned op buffered — OpenSearch keeps a non-retryable bulk item;
        milvus/qdrant/postgres/mongo keep the whole buffer — and every later
        ``_insert_done()`` replays it, even after the caller submits otherwise
        valid work. Discard pending on ``IndexFlushError`` so the buffer is
        clean for the next attempt, then re-raise so the failure still
        surfaces to the caller.

        WARNING: do NOT use this on deletion paths. ``_discard_pending_index_ops``
        drops pending DELETES too, but deletes are not regenerable by
        reprocessing (the document is being removed, nothing re-issues them).
        Dropping them — while a deletion may still report success — would leave
        stale vectors/KV searchable. Deletion paths must use plain
        ``_insert_done`` so failed deletes stay buffered for a later retry.
        """
        try:
            # 等待常规的插入完成逻辑。
            await self._insert_done()
        except IndexFlushError:
            # 如果发生了刷写错误，说明写入数据库失败，未落盘的脏数据可能残留在缓存缓冲区。
            # 为了防止下次调用时再次把坏数据发往服务器，这里需要丢弃所有挂起的未完成索引操作。
            # skip_enqueue_owned=False 表示连同全量文档的入队缓冲区也一起清理。
            await self._discard_pending_index_ops(skip_enqueue_owned=False)
            # 重新向上抛出异常，让上层调用者知道发生了错误。
            raise

    # 普通同步函数，用于向外暴露同步调用的接口。
    def insert_custom_kg(
        self, custom_kg: dict[str, Any], full_doc_id: str = None
    ) -> None:
        # _run_sync: 自定义辅助函数，用于在同步环境（如普通 Python 线程）中安全运行异步协程。
        # 这里把异步的 ainsert_custom_kg 包装并同步运行。
        _run_sync(
            lambda: self.ainsert_custom_kg(custom_kg, full_doc_id),
            sync_name="insert_custom_kg",
            async_name="ainsert_custom_kg",
            owning_loop=self._owning_loop,
        )

    # async def: 异步函数。此函数支持异步插入用户自定义的知识图谱数据（含 chunks, entities, relationships）。
    # custom_kg: 字典类型，包含自定义的图谱数据。
    # full_doc_id: 关联的文档ID，可选参数，默认为 None。
    async def ainsert_custom_kg(
        self,
        custom_kg: dict[str, Any],
        full_doc_id: str = None,
    ) -> None:
        # 标志变量：代表底层存储数据是否有更新，如果有，后续需要执行 _insert_done 完成落盘。
        update_storage = False
        try:
            # 存储格式化后的所有分块数据的字典，键为 chunk_id，值为分块信息字典。
            all_chunks_data: dict[str, dict[str, str]] = {}
            # 映射表：将原始数据的 source_id 映射到自动生成的唯一 chunk_id，供后续实体关联时使用。
            chunk_to_source_map: dict[str, str] = {}
            
            # 遍历 custom_kg 中键为 "chunks" 的列表。若无此键，则返回空列表 []。
            for chunk_data in custom_kg.get("chunks", []):
                # 规范化/清理文本内容，确保编码格式安全，避免非法字符导致分词或存储失败。
                chunk_content = sanitize_text_for_encoding(chunk_data["content"])
                # 获取原数据中的源ID。
                source_id = chunk_data["source_id"]
                # 规范化文件路径。如果没有提供 file_path 字段，则默认标记为 "custom_kg"。
                file_path = normalize_document_file_path(
                    chunk_data.get("file_path", "custom_kg")
                )
                # 使用分词器对内容进行编码，并使用 len() 计算分块占用的 token 数量。
                # 【什么是 token？】
                # 大语言模型不直接读取文字，而是把文字拆分成称为 token 的语义单元（通常一个单词或 1-2 个汉字是一个 token）。
                tokens = len(self.tokenizer.encode(chunk_content))
                # 获取分块在文档中的顺序索引，若无此字段则默认为 0。
                chunk_order_index = (
                    0
                    if "chunk_order_index" not in chunk_data.keys()
                    else chunk_data["chunk_order_index"]
                )
                # 根据文本内容计算 MD5 哈希作为分块的唯一 ID，并加上 "chunk-" 前缀，确保内容相同的分块产生相同的 ID。
                chunk_id = compute_mdhash_id(chunk_content, prefix="chunk-")

                # 构建最终写入存储的规范化分块记录。
                chunk_entry = {
                    "content": chunk_content,
                    "source_id": source_id,
                    "tokens": tokens,
                    "chunk_order_index": chunk_order_index,
                    "full_doc_id": full_doc_id
                    if full_doc_id is not None
                    else source_id,
                    "file_path": file_path,
                    # 将状态设置为已处理完成（PROCESSED）。
                    "status": DocStatus.PROCESSED,
                }
                # 将该记录存入大字典中。
                all_chunks_data[chunk_id] = chunk_entry
                # 记录源ID到分块ID的映射。
                chunk_to_source_map[source_id] = chunk_id
                # 标记存储有更新。
                update_storage = True

            # 如果解析出了分块数据，则并发更新向量数据库与文本块键值库。
            if all_chunks_data:
                # 使用 asyncio.gather 并发执行两个异步数据库更新操作：
                # 1. self.chunks_vdb.upsert(all_chunks_data): 写入向量数据库（用于相似度语义搜索）
                # 2. self.text_chunks.upsert(all_chunks_data): 写入文本键值库（用于根据 ID 快速获取文本原文）
                await asyncio.gather(
                    self.chunks_vdb.upsert(all_chunks_data),
                    self.text_chunks.upsert(all_chunks_data),
                )

            # 实体去重：为确保向后兼容的串行插入语义，对每一个 entity_name，仅保留最后一个声明。
            deduped_entities: dict[str, dict[str, Any]] = {}
            for entity_data in custom_kg.get("entities", []):
                entity_name = entity_data["entity_name"]
                # pop(key, default): 如果 key 存在则移除它并返回；此处用于清除可能重复的旧键。
                deduped_entities.pop(entity_name, None)
                deduped_entities[entity_name] = entity_data

            # 批量准备插入图谱的实体节点数据。
            all_entities_data: list[dict[str, str]] = []
            entity_nodes: list[tuple[str, dict[str, str]]] = []
            for entity_data in deduped_entities.values():
                entity_name = entity_data["entity_name"]
                # 如果没有 entity_type 字段，则默认分类为 "UNKNOWN"。
                entity_type = entity_data.get("entity_type", "UNKNOWN")
                # 如果没有提供实体描述，则给出默认文字。
                description = entity_data.get("description", "No description provided")
                # 寻找关联的源文本分块。
                source_chunk_id = entity_data.get("source_id", "UNKNOWN")
                source_id = chunk_to_source_map.get(source_chunk_id, "UNKNOWN")
                file_path = normalize_document_file_path(
                    entity_data.get("file_path", "custom_kg")
                )

                # 如果无法映射到任何已知的 source_id，输出警告日志。
                if source_id == "UNKNOWN":
                    logger.warning(
                        f"Entity '{entity_name}' has an UNKNOWN source_id. Please check the source mapping."
                    )

                # 构建图数据库节点的基础元数据。
                node_data: dict[str, str] = {
                    "entity_id": entity_name,
                    "entity_type": entity_type,
                    "description": description,
                    "source_id": source_id,
                    "file_path": file_path,
                    "created_at": int(time.time()), # 记录当前秒级时间戳。
                }
                # 图节点采用 (节点标识符, 属性字典) 的元组结构存储。
                entity_nodes.append((entity_name, node_data))
                # 复制一份节点数据，额外记录实体名字，作为向量库的写入输入。
                node_data_copy = dict(node_data)
                node_data_copy["entity_name"] = entity_name
                all_entities_data.append(node_data_copy)
                # 标记需要更新存储。
                update_storage = True

            # 关系去重：因为图谱中的关系无方向，所以根据两端节点的排序键元组 tuple(sorted((src, tgt))) 确定唯一关系，仅保留最后一次更新。
            deduped_relationships: dict[tuple[str, str], dict[str, Any]] = {}
            for relationship_data in custom_kg.get("relationships", []):
                src_id = relationship_data["src_id"]
                tgt_id = relationship_data["tgt_id"]
                # 排序后组合成元组，使 A-B 和 B-A 被视作同一条边。
                relation_key = tuple(sorted((src_id, tgt_id)))
                deduped_relationships.pop(relation_key, None)
                deduped_relationships[relation_key] = relationship_data

            # 构建粗粒度存储键级锁的键名集合 (lock_key_set)。
            # 为了防止并行插入同一个实体/边产生数据写冲突，通过收集所有涉及的实体名，后续给它们加上异步排他锁。
            lock_key_set: set[str] = {entity_name for entity_name, _ in entity_nodes}
            for relationship_data in deduped_relationships.values():
                lock_key_set.add(relationship_data["src_id"])
                lock_key_set.add(relationship_data["tgt_id"])

            # 确定当前隔离的 Workspace，如果指定了工作区，则将 GraphDB 的锁命名空间进行隔离，防范干扰。
            workspace = self.workspace or ""
            namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"

            # 定义一个内部异步函数，集中执行具体的底层写入。
            async def _do_graph_and_vdb_writes() -> None:
                # 1. 批量写入实体节点到图数据库中。
                if entity_nodes:
                    await self.chunk_entity_relation_graph.upsert_nodes_batch(
                        entity_nodes
                    )

                # 2. 批量将关系边写入图谱。
                all_relationships_data: list[dict[str, str]] = []
                edge_list: list[tuple[str, str, dict[str, str]]] = []

                # 提取所有关系两端节点的唯一标识。
                needed_node_ids: set[str] = set()
                for relationship_data in deduped_relationships.values():
                    needed_node_ids.add(relationship_data["src_id"])
                    needed_node_ids.add(relationship_data["tgt_id"])

                # 批量检测这些节点是否已经在图数据库中存在。
                existing_nodes = await self.chunk_entity_relation_graph.has_nodes_batch(
                    list(needed_node_ids)
                )

                # 对于关系中涉及、但在图数据库中缺失的节点，自动构建 UNKNOWN 占位节点，防止由于缺少顶点导致边无法建立。
                missing_nodes: list[tuple[str, dict[str, str]]] = []
                for relationship_data in deduped_relationships.values():
                    src_id = relationship_data["src_id"]
                    tgt_id = relationship_data["tgt_id"]
                    source_chunk_id = relationship_data.get("source_id", "UNKNOWN")
                    source_id = chunk_to_source_map.get(source_chunk_id, "UNKNOWN")
                    file_path = normalize_document_file_path(
                        relationship_data.get("file_path", "custom_kg")
                    )

                    if source_id == "UNKNOWN":
                        logger.warning(
                            f"Relationship from '{src_id}' to '{tgt_id}' has an UNKNOWN source_id. Please check the source mapping."
                        )

                    # 遍历源节点和目标节点，如果它们都不在已有节点集合中，就批量创建占位顶点。
                    for need_insert_id in [src_id, tgt_id]:
                        if need_insert_id not in existing_nodes:
                            missing_nodes.append(
                                (
                                    need_insert_id,
                                    {
                                        "entity_id": need_insert_id,
                                        "source_id": source_id,
                                        "description": "UNKNOWN",
                                        "entity_type": "UNKNOWN",
                                        "file_path": file_path,
                                        "created_at": int(time.time()),
                                    },
                                )
                            )
                            existing_nodes.add(need_insert_id)

                    normalized_src_id, normalized_tgt_id = sorted((src_id, tgt_id))

                    # 关系边的属性字典。
                    edge_data = {
                        "weight": relationship_data.get("weight", 1.0),
                        "description": relationship_data["description"],
                        "keywords": relationship_data["keywords"],
                        "source_id": source_id,
                        "file_path": file_path,
                        "created_at": int(time.time()),
                    }
                    # 边的存储结构为 (起点, 终点, 边属性字典)。
                    edge_list.append((src_id, tgt_id, edge_data))

                    # 记录扁平的关系列表。
                    all_relationships_data.append(
                        {
                            "src_id": normalized_src_id,
                            "tgt_id": normalized_tgt_id,
                            "description": relationship_data["description"],
                            "keywords": relationship_data["keywords"],
                            "source_id": source_id,
                            "weight": relationship_data.get("weight", 1.0),
                            "file_path": file_path,
                            "created_at": int(time.time()),
                        }
                    )

                # 批量更新缺失的占位顶点。
                if missing_nodes:
                    await self.chunk_entity_relation_graph.upsert_nodes_batch(
                        missing_nodes
                    )

                # 批量更新所有的边。
                if edge_list:
                    await self.chunk_entity_relation_graph.upsert_edges_batch(edge_list)

                # 3. 异步构建并并行写入实体和关系的向量空间数据。
                # 实体向量内容为：名称 + 描述。
                data_for_entities_vdb = {
                    compute_mdhash_id(dp["entity_name"], prefix="ent-"): {
                        "content": dp["entity_name"] + "\n" + dp["description"],
                        "entity_name": dp["entity_name"],
                        "source_id": dp["source_id"],
                        "description": dp["description"],
                        "entity_type": dp["entity_type"],
                        "file_path": dp.get("file_path", "custom_kg"),
                    }
                    for dp in all_entities_data
                }

                # 关系向量内容为：关键词 + 两端节点名 + 关系描述。
                data_for_rels_vdb = {
                    compute_mdhash_id(dp["src_id"] + dp["tgt_id"], prefix="rel-"): {
                        "src_id": dp["src_id"],
                        "tgt_id": dp["tgt_id"],
                        "source_id": dp["source_id"],
                        "content": f"{dp['keywords']}\t{dp['src_id']}\n{dp['tgt_id']}\n{dp['description']}",
                        "keywords": dp["keywords"],
                        "description": dp["description"],
                        "weight": dp["weight"],
                        "file_path": dp.get("file_path", "custom_kg"),
                    }
                    for dp in all_relationships_data
                }

                # 过滤出过期的遗留关系ID，用于稍后清理向量数据库中不再需要的旧边索引。
                legacy_rel_ids_to_delete = sorted(
                    {
                        rel_id
                        for dp in all_relationships_data
                        for rel_id in make_relation_vdb_ids(dp["src_id"], dp["tgt_id"])[
                            1:
                        ]
                    }
                )

                # 并行执行两个向量数据库的 upsert 操作（提高 I/O 效率）。
                await asyncio.gather(
                    self.entities_vdb.upsert(data_for_entities_vdb),
                    self.relationships_vdb.upsert(data_for_rels_vdb),
                )

                # 如果有垃圾旧向量需要删除，执行异步删除。
                if legacy_rel_ids_to_delete:
                    await self.relationships_vdb.delete(legacy_rel_ids_to_delete)

            # 根据需要上锁的实体/边集合 lock_key_set 进行上锁保护。
            if lock_key_set:
                if entity_nodes or deduped_relationships:
                    update_storage = True
                # async with get_storage_keyed_lock: 基于键值排序后批量上锁，可以安全排他且防范死锁。
                async with get_storage_keyed_lock(
                    sorted(lock_key_set),
                    namespace=namespace,
                    enable_logging=False,
                ):
                    # 在锁的屏障内安全写入。
                    await _do_graph_and_vdb_writes()
            else:
                # 没有任何实体/关系可插入时，直接无锁安全写入。
                await _do_graph_and_vdb_writes()

        except Exception as e:
            # 捕获意外的失败，记录错误并向上抛出。
            logger.error(f"Error in ainsert_custom_kg: {e}")
            raise
        finally:
            # finally: 不管是否抛出异常，都会执行的清理快。
            # 如果存储有更新过（update_storage == True），则调用同步刷盘/持久化逻辑。
            if update_storage:
                await self._insert_done_with_cleanup()

    def query(
        self,
        query: str,
        param: QueryParam = QueryParam(),
        system_prompt: str | None = None,
    ) -> str | Iterator[str]:
        """
        Perform a sync query.

        Args:
            query (str): The query to be executed.
            param (QueryParam): Configuration parameters for query execution.
            prompt (Optional[str]): Custom prompts for fine-tuned control over the system's behavior. Defaults to None, which uses PROMPTS["rag_response"].

        Returns:
            str: The result of the query execution.
        """
        return _run_sync(  # type: ignore
            lambda: self.aquery(query, param, system_prompt),
            sync_name="query",
            async_name="aquery",
            owning_loop=self._owning_loop,
        )

    async def aquery(
        self,
        query: str,
        param: QueryParam = QueryParam(),
        system_prompt: str | None = None,
    ) -> str | AsyncIterator[str]:
        """异步查询 - LightRAG 的核心查询方法（推荐使用）

        【查询流程】
        1. 根据查询模式（local/global/hybrid/mix/naive）检索相关内容
        2. 将检索到的实体、关系、文本块组装成上下文
        3. 将上下文 + 用户问题发送给 LLM 生成最终答案

        【查询模式说明】
        - local: 局部检索，专注于特定实体的相关信息
        - global: 全局检索，基于社区/摘要的广泛知识检索
        - hybrid: 混合模式，结合 local 和 global
        - naive: 纯向量检索，不使用知识图谱
        - mix: 整合 KG 和向量检索（推荐配合重排序使用）

        参数:
            query: 用户的问题/查询文本
            param: 查询参数（包含模式、top_k、token 限制等配置）
            system_prompt: 自定义系统提示词（控制 LLM 的回答风格）

        返回:
            - 非流式: 返回字符串（完整答案）
            - 流式: 返回异步迭代器（逐字输出）
        """
        # 调用新的 aquery_llm 函数获取完整结果
        result = await self.aquery_llm(query, param, system_prompt)

        # 提取 LLM 响应（向后兼容：只返回 LLM 的回答内容）
        llm_response = result.get("llm_response", {})

        # 根据是否为流式模式返回不同格式
        if llm_response.get("is_streaming"):
            return llm_response.get("response_iterator")  # 流式：返回异步迭代器
        else:
            return llm_response.get("content", "")  # 非流式：返回完整字符串

    # ==================== 数据检索方法（不调用 LLM，只返回结构化数据） ====================

    def query_data(
        self,
        query: str,
        param: QueryParam = QueryParam(),
    ) -> dict[str, Any]:
        """同步数据检索接口 - 返回结构化检索结果，不经过 LLM 生成答案

        【使用场景】
        当你只需要获取"系统检索到了哪些实体/关系/文本块"，
        而不需要 LLM 生成自然语言答案时，使用此方法。
        例如：前端展示检索结果、调试检索质量等。

        参数:
            query: 查询文本（用户的问题）
            param: 查询参数（控制检索行为，与 aquery 相同）

        返回:
            dict: 结构化的检索结果字典（包含实体、关系、文本块等）
        """
        # 使用 _run_sync 将异步方法包装为同步调用
        return _run_sync(
            lambda: self.aquery_data(query, param),
            sync_name="query_data",
            async_name="aquery_data",
            owning_loop=self._owning_loop,
        )

    async def aquery_data(
        self,
        query: str,
        param: QueryParam = QueryParam(),
    ) -> dict[str, Any]:
        """异步数据检索接口 - 返回结构化检索结果，不经过 LLM 生成

        【工作原理】
        复用与 aquery 相同的检索逻辑，但在 LLM 生成步骤之前停止，
        直接返回最终处理好的实体、关系和文本块数据。

        参数:
            query: 查询文本
            param: 查询参数（控制检索行为）

        返回:
            dict: 结构化数据结果，格式如下：
            - 成功: {"status": "success", "data": {"entities": [...], "relationships": [...], "chunks": [...]}}
            - 失败: {"status": "failure", "message": "错误描述", "data": {}}

            **Success Response:**
            ```python
            {
                "status": "success",
                "message": "Query executed successfully",
                "data": {
                    "entities": [
                        {
                            "entity_name": str,      # Entity identifier
                            "entity_type": str,      # Entity category/type
                            "description": str,      # Entity description
                            "source_id": str,        # Source chunk references
                            "file_path": str,        # Origin file path
                            "created_at": str,       # Creation timestamp
                            "reference_id": str      # Reference identifier for citations
                        }
                    ],
                    "relationships": [
                        {
                            "src_id": str,           # Source entity name
                            "tgt_id": str,           # Target entity name
                            "description": str,      # Relationship description
                            "keywords": str,         # Relationship keywords
                            "weight": float,         # Relationship strength
                            "source_id": str,        # Source chunk references
                            "file_path": str,        # Origin file path
                            "created_at": str,       # Creation timestamp
                            "reference_id": str      # Reference identifier for citations
                        }
                    ],
                    "chunks": [
                        {
                            "content": str,          # Document chunk content
                            "file_path": str,        # Origin file path
                            "chunk_id": str,         # Unique chunk identifier
                            "reference_id": str      # Reference identifier for citations
                        }
                    ],
                    "references": [
                        {
                            "reference_id": str,     # Reference identifier
                            "file_path": str         # Corresponding file path
                        }
                    ]
                },
                "metadata": {
                    "query_mode": str,           # Query mode used ("local", "global", "hybrid", "mix", "naive", "bypass")
                    "keywords": {
                        "high_level": List[str], # High-level keywords extracted
                        "low_level": List[str]   # Low-level keywords extracted
                    },
                    "processing_info": {
                        "total_entities_found": int,        # Total entities before truncation
                        "total_relations_found": int,       # Total relations before truncation
                        "entities_after_truncation": int,   # Entities after token truncation
                        "relations_after_truncation": int,  # Relations after token truncation
                        "merged_chunks_count": int,          # Chunks before final processing
                        "final_chunks_count": int            # Final chunks in result
                    }
                }
            }
            ```

            **Query Mode Differences:**
            - **local**: Focuses on entities and their related chunks based on low-level keywords
            - **global**: Focuses on relationships and their connected entities based on high-level keywords
            - **hybrid**: Combines local and global results using round-robin merging
            - **mix**: Includes knowledge graph data plus vector-retrieved document chunks
            - **naive**: Only vector-retrieved chunks, entities and relationships arrays are empty
            - **bypass**: All data arrays are empty, used for direct LLM queries

            ** processing_info is optional and may not be present in all responses, especially when query result is empty**

            **Failure Response:**
            ```python
            {
                "status": "failure",
                "message": str,  # Error description
                "data": {}       # Empty data object
            }
            ```

            **Common Failure Cases:**
            - Empty query string
            - Both high-level and low-level keywords are empty
            - Query returns empty dataset
            - Missing tokenizer or system configuration errors

        Note:
            The function adapts to the new data format from convert_to_user_format where
            actual data is nested under the 'data' field, with 'status' and 'message'
            fields at the top level.
        """
        # 构建全局配置字典（包含所有存储实例、LLM 函数、分词器等）
        global_config = self._build_global_config()

        # 创建查询参数的副本，避免修改原始参数对象
        # 【重要】设置 only_need_context=True，表示只需要检索上下文，不需要 LLM 生成答案
        data_param = QueryParam(
            mode=param.mode,                    # 检索模式（local/global/hybrid/mix/naive）
            only_need_context=True,             # 跳过 LLM 生成，只获取上下文和数据
            only_need_prompt=False,             # 不需要提示词
            response_type=param.response_type,  # 响应类型
            stream=False,                       # 数据检索不需要流式输出
            top_k=param.top_k,                  # 检索的实体/关系数量
            chunk_top_k=param.chunk_top_k,      # 检索的文本块数量
            max_entity_tokens=param.max_entity_tokens,    # 实体信息最大 token 数
            max_relation_tokens=param.max_relation_tokens, # 关系信息最大 token 数
            max_total_tokens=param.max_total_tokens,      # 总上下文最大 token 数
            hl_keywords=param.hl_keywords,      # 高层关键词（用于全局检索）
            ll_keywords=param.ll_keywords,      # 低层关键词（用于局部检索）
            conversation_history=param.conversation_history,  # 对话历史
            user_prompt=param.user_prompt,      # 用户自定义提示词
            enable_rerank=param.enable_rerank,  # 是否启用重排序
        )

        # 初始化查询结果为 None（如果后续没有匹配的模式，则保持 None）
        query_result = None

        # 根据查询模式选择不同的检索策略
        if data_param.mode in ["local", "global", "hybrid", "mix"]:
            # 知识图谱检索模式：使用实体/关系向量库 + 图存储进行检索
            logger.debug(f"[aquery_data] Using kg_query for mode: {data_param.mode}")
            query_result = await kg_query(
                query.strip(),                          # 去除首尾空白的查询文本
                self.chunk_entity_relation_graph,       # 知识图谱存储实例
                self.entities_vdb,                      # 实体向量数据库
                self.relationships_vdb,                 # 关系向量数据库
                self.text_chunks,                       # 文本块 KV 存储
                data_param,                             # 查询参数（only_need_context=True）
                global_config,                          # 全局配置
                hashing_kv=self.llm_response_cache,     # LLM 缓存（用于缓存关键词提取结果）
                system_prompt=None,                     # 无系统提示词
                chunks_vdb=self.chunks_vdb,             # 文本块向量数据库（mix 模式用）
            )
        elif data_param.mode == "naive":
            # 纯向量检索模式：不使用知识图谱，直接搜索文本块向量
            logger.debug(f"[aquery_data] Using naive_query for mode: {data_param.mode}")
            query_result = await naive_query(
                query.strip(),                          # 查询文本
                self.chunks_vdb,                        # 文本块向量数据库
                data_param,                             # 查询参数
                global_config,                          # 全局配置
                hashing_kv=self.llm_response_cache,     # LLM 缓存
                system_prompt=None,                     # 无系统提示词
                text_chunks_db=self.text_chunks,        # 文本块 KV 存储（获取完整文本）
            )
        elif data_param.mode == "bypass":
            # bypass 模式：跳过所有检索，直接返回空数据
            logger.debug("[aquery_data] Using bypass mode")
            # 使用 convert_to_user_format 将空数据转换为用户友好的格式
            empty_raw_data = convert_to_user_format(
                [],  # 无实体
                [],  # 无关系
                [],  # 无文本块
                [],  # 无引用
                "bypass",  # 模式标识
            )
            # 创建空的查询结果对象
            query_result = QueryResult(content="", raw_data=empty_raw_data)
        else:
            # 未知的查询模式，抛出错误
            raise ValueError(f"Unknown mode {data_param.mode}")

        # 处理查询结果
        if query_result is None:
            # 查询未返回结果（可能是关键词为空或检索无匹配）
            no_result_message = "Query returned no results"
            if data_param.mode == "naive":
                no_result_message = "No relevant document chunks found."
            # 构建失败响应
            final_data: dict[str, Any] = {
                "status": "failure",          # 状态：失败
                "message": no_result_message,  # 错误信息
                "data": {},                    # 空数据
                "metadata": {                  # 元数据（用于调试）
                    "failure_reason": "no_results",  # 失败原因
                    "mode": data_param.mode,          # 使用的查询模式
                },
            }
            logger.info("[aquery_data] Query returned no results.")
        else:
            # 查询成功，提取原始数据
            final_data = query_result.raw_data or {}

            # 记录最终结果统计信息（实体数、关系数、文本块数）
            if final_data and "data" in final_data:
                data_section = final_data["data"]
                entities_count = len(data_section.get("entities", []))
                relationships_count = len(data_section.get("relationships", []))
                chunks_count = len(data_section.get("chunks", []))
                logger.debug(
                    f"[aquery_data] Final result: {entities_count} entities, {relationships_count} relationships, {chunks_count} chunks"
                )
            else:
                logger.warning("[aquery_data] No data section found in query result")

        # 查询完成后的清理工作（刷新缓存等）
        await self._query_done()
        # 返回最终的结构化数据
        return final_data

    # ==================== 完整查询方法（检索 + LLM 生成） ====================

    async def aquery_llm(
        self,
        query: str,
        param: QueryParam = QueryParam(),
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """异步完整查询接口 - 返回结构化检索结果 + LLM 生成的答案

        【与 aquery 的区别】
        - aquery: 只返回 LLM 的回答文本（字符串）
        - aquery_llm: 返回完整字典，包含结构化数据 + LLM 回答

        【工作流程】
        1. 根据查询模式执行检索（kg_query 或 naive_query）
        2. 将检索结果 + 用户问题发送给 LLM 生成答案
        3. 返回包含数据和答案的完整响应

        参数:
            query: 查询文本
            param: 查询参数（控制检索和 LLM 行为）
            system_prompt: 可选的自定义系统提示词

        返回:
            dict: 完整响应，包含:
            - status: "success" 或 "failure"
            - data: 结构化检索数据（实体、关系、文本块）
            - llm_response: {content, response_iterator, is_streaming}
        """
        # 记录调试日志
        logger.debug(f"[aquery_llm] Query param: {param}")

        # 构建全局配置（包含所有存储实例、LLM 函数等）
        global_config = self._build_global_config()

        try:
            # 初始化查询结果
            query_result = None

            # 根据查询模式选择不同的检索策略
            if param.mode in ["local", "global", "hybrid", "mix"]:
                # 知识图谱检索：使用实体/关系向量库 + 图存储
                query_result = await kg_query(
                    query.strip(),                      # 查询文本
                    self.chunk_entity_relation_graph,   # 知识图谱
                    self.entities_vdb,                  # 实体向量库
                    self.relationships_vdb,             # 关系向量库
                    self.text_chunks,                   # 文本块存储
                    param,                              # 查询参数
                    global_config,                      # 全局配置
                    hashing_kv=self.llm_response_cache, # LLM 缓存
                    system_prompt=system_prompt,        # 系统提示词
                    chunks_vdb=self.chunks_vdb,         # 文本块向量库
                )
            elif param.mode == "naive":
                # 纯向量检索：直接搜索文本块向量
                query_result = await naive_query(
                    query.strip(),                      # 查询文本
                    self.chunks_vdb,                    # 文本块向量库
                    param,                              # 查询参数
                    global_config,                      # 全局配置
                    hashing_kv=self.llm_response_cache, # LLM 缓存
                    system_prompt=system_prompt,        # 系统提示词
                    text_chunks_db=self.text_chunks,    # 文本块 KV 存储
                )
            elif param.mode == "bypass":
                # bypass 模式：跳过知识检索，直接将问题发送给 LLM
                # 使用较高的优先级（摘要优先级）调用 LLM
                use_llm_func = partial(
                    global_config["role_llm_funcs"]["query"],  # 获取查询角色的 LLM 函数
                    _priority=DEFAULT_SUMMARY_PRIORITY,        # 设置优先级
                )

                # 如果未指定流式模式，默认启用流式输出
                param.stream = True if param.stream is None else param.stream
                # 调用 LLM 生成回答
                response = await use_llm_func(
                    query.strip(),                          # 用户问题
                    system_prompt=system_prompt,            # 系统提示词
                    history_messages=param.conversation_history,  # 对话历史
                    enable_cot=True,                        # 启用思维链（Chain of Thought）
                    stream=param.stream,                    # 是否流式输出
                )
                # 根据响应类型返回不同格式
                if type(response) is str:
                    # 非流式：返回完整字符串
                    return {
                        "status": "success",
                        "message": "Bypass mode LLM non streaming response",
                        "data": {},
                        "metadata": {},
                        "llm_response": {
                            "content": response,           # 完整的回答文本
                            "response_iterator": None,     # 无迭代器
                            "is_streaming": False,         # 非流式
                        },
                    }
                else:
                    # 流式：返回异步迭代器
                    return {
                        "status": "success",
                        "message": "Bypass mode LLM streaming response",
                        "data": {},
                        "metadata": {},
                        "llm_response": {
                            "content": None,               # 无完整内容
                            "response_iterator": response, # 异步迭代器（逐字输出）
                            "is_streaming": True,          # 流式模式
                        },
                    }
            else:
                # 未知模式，抛出错误
                raise ValueError(f"Unknown mode {param.mode}")

            # 查询完成后的清理工作（刷新缓存）
            await self._query_done()

            # 检查查询结果是否为空
            if query_result is None:
                # 检索无结果，返回失败响应 + 默认失败提示
                return {
                    "status": "failure",
                    "message": "Query returned no results",
                    "data": {},
                    "metadata": {
                        "failure_reason": "no_results",
                        "mode": param.mode,
                    },
                    "llm_response": {
                        "content": PROMPTS["fail_response"],  # 预定义的失败提示文本
                        "response_iterator": None,
                        "is_streaming": False,
                    },
                }

            # 查询成功：将 LLM 响应附加到结构化数据中
            raw_data = query_result.raw_data or {}
            raw_data["llm_response"] = {
                "content": query_result.content       # 非流式时的完整回答
                if not query_result.is_streaming
                else None,
                "response_iterator": query_result.response_iterator  # 流式时的迭代器
                if query_result.is_streaming
                else None,
                "is_streaming": query_result.is_streaming,  # 是否流式
            }

            return raw_data

        except Exception as e:
            # 查询过程中发生异常，返回错误响应
            logger.error(f"Query failed: {e}")
            return {
                "status": "failure",
                "message": f"Query failed: {str(e)}",
                "data": {},
                "metadata": {},
                "llm_response": {
                    "content": None,
                    "response_iterator": None,
                    "is_streaming": False,
                },
            }

    def query_llm(
        self,
        query: str,
        param: QueryParam = QueryParam(),
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """同步完整查询接口 - aquery_llm 的同步版本

        【使用场景】
        当你的代码不是异步环境（没有 async/await）时，使用此方法。
        功能与 aquery_llm 完全相同，只是调用方式不同。

        参数:
            query: 查询文本
            param: 查询参数
            system_prompt: 可选的系统提示词

        返回:
            dict: 与 aquery_llm 相同的完整响应格式
        """
        # 使用 _run_sync 将异步方法包装为同步调用
        return _run_sync(
            lambda: self.aquery_llm(query, param, system_prompt),
            sync_name="query_llm",
            async_name="aquery_llm",
            owning_loop=self._owning_loop,
        )

    async def _query_done(self):
        """查询完成后的清理工作

        刷新 LLM 响应缓存，确保缓存数据持久化到存储后端。
        【为什么需要这个？】
        为了提高性能，缓存数据先写入内存缓冲区，
        查询结束后统一刷新到磁盘/数据库，减少 I/O 次数。
        """
        # 通知缓存存储：本批次写入完成，请刷新到持久化存储
        await self.llm_response_cache.index_done_callback()

    # ==================== 删除操作辅助方法 ====================

    async def _update_delete_retry_state(
        self,
        doc_id: str,
        doc_status_data: dict[str, Any],
        *,
        deletion_stage: str,
        doc_llm_cache_ids: list[str],
        error_message: str | None = None,
        failed: bool,
    ) -> dict[str, Any]:
        """持久化删除重试元数据，返回更新后的状态记录

        【作用】
        当删除操作失败时，记录失败信息到文档状态的 metadata 中，
        这样下次重试时可以知道上次失败在哪个阶段，以及需要清理哪些 LLM 缓存。

        参数:
            doc_id: 文档 ID
            doc_status_data: 当前文档状态数据
            deletion_stage: 删除失败的阶段（如 "delete_chunks"、"delete_entities" 等）
            doc_llm_cache_ids: 需要清理的 LLM 缓存 ID 列表
            error_message: 错误信息（失败时提供）
            failed: 是否失败

        返回:
            dict: 更新后的文档状态数据
        """
        # 获取现有的 metadata（元数据）字典
        metadata = doc_status_data.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}  # 如果 metadata 不是字典，初始化为空字典

        # 从 metadata 中获取之前保存的 LLM 缓存 ID（用于重试时继续清理）
        backup_cache_ids = normalize_string_list(
            metadata.get("deletion_llm_cache_ids", []),
            context=f"doc {doc_id} metadata.deletion_llm_cache_ids",
        )
        # 优先使用本次收集的缓存 ID，否则使用之前备份的
        retry_cache_ids = doc_llm_cache_ids or backup_cache_ids

        # 构建更新后的 metadata
        updated_metadata = dict(metadata)  # 复制一份，避免修改原始数据
        if retry_cache_ids:
            updated_metadata["deletion_llm_cache_ids"] = retry_cache_ids
        # 记录最后一次删除尝试的时间戳（UTC 时间）
        updated_metadata["last_deletion_attempt_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        # 根据是否失败，设置或清除失败标记
        if failed:
            updated_metadata["deletion_failed"] = True           # 标记删除失败
            updated_metadata["deletion_failure_stage"] = deletion_stage  # 记录失败阶段
        else:
            # 成功时清除失败标记
            updated_metadata.pop("deletion_failed", None)
            updated_metadata.pop("deletion_failure_stage", None)

        # 构建完整的更新后状态数据
        updated_status_data = {
            **doc_status_data,  # 展开原始数据（保留所有原有字段）
            "updated_at": datetime.now(timezone.utc).isoformat(),  # 更新时间
            "metadata": updated_metadata,  # 更新后的元数据
            "error_msg": error_message if failed else "",  # 错误信息（成功时清空）
        }

        # 将更新后的状态写入存储
        await self.doc_status.upsert({doc_id: updated_status_data})
        return updated_status_data

    async def _get_existing_llm_cache_ids(self, cache_ids: list[str]) -> list[str]:
        """返回仍然存在于缓存存储中的缓存 ID

        【为什么需要这个方法？】
        某些 KV 存储后端在删除失败时只记录日志而不抛出异常，
        所以调用者必须在删除后验证哪些记录仍然存在。

        参数:
            cache_ids: 要检查的缓存 ID 列表

        返回:
            list[str]: 仍然存在的缓存 ID 列表（如果全部删除成功则返回空列表）
        """
        # 如果没有缓存存储或没有要检查的 ID，直接返回空列表
        if not self.llm_response_cache or not cache_ids:
            return []

        try:
            # 批量查询这些缓存 ID 是否仍然存在
            existing_records = await self.llm_response_cache.get_by_ids(cache_ids)
        except Exception as verification_error:
            # 查询失败时抛出异常（删除可能已成功，但无法确认）
            raise Exception(
                f"Failed to verify LLM cache deletion "
                f"(delete may have succeeded): {verification_error}"
            ) from verification_error
        # 过滤出仍然存在的缓存 ID（record 不为 None 表示仍存在）
        return [
            cache_id
            for cache_id, record in zip(cache_ids, existing_records)
            if record is not None
        ]

    # ==================== 缓存管理方法 ====================

    async def aclear_cache(self) -> None:
        """清空所有 LLM 响应缓存

        【使用场景】
        - 切换了嵌入模型后，需要清空缓存重新生成
        - 缓存数据损坏需要重置
        - 释放存储空间

        示例:
            await rag.aclear_cache()  # 清空所有缓存
        """
        # 检查是否配置了缓存存储
        if not self.llm_response_cache:
            logger.warning("No cache storage configured")
            return

        try:
            # 使用 drop 方法清空所有缓存数据
            success = await self.llm_response_cache.drop()
            if success:
                logger.info("Cleared all cache")
            else:
                logger.warning("Failed to clear all cache")

            # 刷新缓存存储（确保清空操作持久化）
            await self.llm_response_cache.index_done_callback()

        except Exception as e:
            logger.error(f"Error while clearing cache: {e}")

    def clear_cache(self) -> None:
        """同步版本的清空缓存方法 - aclear_cache 的同步包装"""
        return _run_sync(
            lambda: self.aclear_cache(),
            sync_name="clear_cache",
            async_name="aclear_cache",
            owning_loop=self._owning_loop,
        )

    # ==================== 文档状态查询方法 ====================

    async def get_docs_by_status(
        self, status: DocStatus
    ) -> dict[str, DocProcessingStatus]:
        """根据状态获取文档列表

        【使用场景】
        查询所有处于特定状态的文档，例如：
        - 查询所有待处理的文档: get_docs_by_status(DocStatus.PENDING)
        - 查询所有失败的文档: get_docs_by_status(DocStatus.FAILED)

        参数:
            status: 文档状态枚举值（PENDING/PROCESSING/PROCESSED/FAILED）

        返回:
            dict: 文档 ID 为键，文档状态对象为值的字典
        """
        return await self.doc_status.get_docs_by_status(status)

    async def aget_docs_by_ids(
        self, ids: str | list[str]
    ) -> dict[str, DocProcessingStatus]:
        """根据文档 ID 获取文档处理状态

        【使用场景】
        当你知道文档 ID，想查询其处理进度时使用。
        支持单个 ID 或多个 ID 的批量查询。

        参数:
            ids: 单个文档 ID（字符串）或多个文档 ID（列表）

        返回:
            dict: 文档 ID 为键，状态对象为值的字典（未找到的 ID 不会包含在结果中）
        """
        # 统一处理输入：确保始终是一个 ID 列表
        if isinstance(ids, str):
            # 如果传入的是单个字符串，包装成列表
            id_list = [ids]
        elif (
            ids is None
        ):  # 处理可能的 None 输入（虽然类型提示说不应该）
            logger.warning(
                "aget_docs_by_ids called with None input, returning empty dict."
            )
            return {}
        else:
            # 已经是列表，直接使用
            id_list = ids

        # 如果 ID 列表为空，直接返回空字典
        if not id_list:
            logger.debug("aget_docs_by_ids called with an empty list of IDs.")
            return {}

        # 创建并发任务：同时查询所有文档的状态（提高效率）
        # 【asyncio.gather】并发执行多个异步任务，比逐个等待快得多
        tasks = [self.doc_status.get_by_id(doc_id) for doc_id in id_list]
        # 并发执行所有任务，结果保持与输入相同的顺序
        results_list: list[Optional[DocProcessingStatus]] = await asyncio.gather(*tasks)

        # 构建结果字典：只包含找到的文档
        found_statuses: dict[str, DocProcessingStatus] = {}
        not_found_ids: list[str] = []  # 记录未找到的 ID（用于日志）

        # 遍历结果，将找到的状态加入字典
        for i, status_obj in enumerate(results_list):
            doc_id = id_list[i]  # 获取对应的文档 ID
            if status_obj:
                # 找到了状态对象，加入结果
                found_statuses[doc_id] = status_obj
            else:
                # 未找到，记录到未找到列表
                not_found_ids.append(doc_id)

        # 如果有未找到的文档，记录警告日志
        if not_found_ids:
            logger.warning(
                f"Document statuses not found for the following IDs: {not_found_ids}"
            )

        return found_statuses

    # ==================== 文档删除核心方法 ====================

    async def _purge_doc_chunks_and_kg(
        self,
        doc_id: str,
        chunk_ids: list[str],
        *,
        pipeline_status: dict,
        pipeline_status_lock: Any,
    ) -> None:
        """清除文档的文本块并清理其在知识图谱中的贡献

        【使用场景】
        - 文档重新处理时（process_options 变更），需要先清除旧的文本块和知识图谱数据
        - 未来可能的"仅清除知识图谱"操作

        【工作流程】
        1. 读取 full_entities/full_relations 找出该文档贡献了哪些图节点/边
        2. 对每个受影响的实体/关系，判断是"完全删除"还是"重建"
           - 完全删除：没有其他文档引用这个实体/关系
           - 重建：其他文档也引用了，需要用剩余文本块重新生成描述
        3. 从 chunks_vdb 和 text_chunks 中删除文本块
        4. 删除"完全删除"类型的关系/实体
        5. 持久化图变更
        6. 重建"重建"类型的实体/关系
        7. 删除每文档的 full_entities/full_relations 索引

        【不会触及】
        - doc_status / full_docs 记录（由调用者管理）
        - llm_response_cache（与知识图谱清理无关）
        - 管道忙碑标志（假设调用者已持有管道）

        参数:
            doc_id: 文档 ID
            chunk_ids: 要删除的文本块 ID 列表
            pipeline_status: 管道状态字典（用于进度报告）
            pipeline_status_lock: 管道状态锁（防止并发修改）
        """
        # 如果没有文本块要删除，直接返回（幂等性：多次调用结果相同）
        if not chunk_ids:
            return

        # 创建集合用于快速成员检查（chunk_ids 保持列表以满足存储删除接口要求）
        chunk_ids_set = set(chunk_ids)

        # ---- 1. Analyze affected entities/relations from full_entities/full_relations ----
        entities_to_delete: set[str] = set()
        entities_to_rebuild: dict[str, list[str]] = {}
        relationships_to_delete: set[tuple[str, str]] = set()
        relationships_to_rebuild: dict[tuple[str, str], list[str]] = {}
        entity_chunk_updates: dict[str, list[str]] = {}
        relation_chunk_updates: dict[tuple[str, str], list[str]] = {}

        try:
            doc_entities_data = await self.full_entities.get_by_id(doc_id)
            doc_relations_data = await self.full_relations.get_by_id(doc_id)

            affected_nodes: list[dict[str, Any]] = []
            affected_edges: list[dict[str, Any]] = []

            if doc_entities_data and "entity_names" in doc_entities_data:
                entity_names = doc_entities_data["entity_names"]
                nodes_dict = await self.chunk_entity_relation_graph.get_nodes_batch(
                    entity_names
                )
                for entity_name in entity_names:
                    node_data = nodes_dict.get(entity_name)
                    if node_data:
                        if "id" not in node_data:
                            node_data["id"] = entity_name
                        affected_nodes.append(node_data)

            if doc_relations_data and "relation_pairs" in doc_relations_data:
                relation_pairs = doc_relations_data["relation_pairs"]
                edge_pairs_dicts = [
                    {"src": pair[0], "tgt": pair[1]} for pair in relation_pairs
                ]
                edges_dict = await self.chunk_entity_relation_graph.get_edges_batch(
                    edge_pairs_dicts
                )
                for pair in relation_pairs:
                    src, tgt = pair[0], pair[1]
                    edge_data = edges_dict.get((src, tgt))
                    if edge_data:
                        if "source" not in edge_data:
                            edge_data["source"] = src
                        if "target" not in edge_data:
                            edge_data["target"] = tgt
                        affected_edges.append(edge_data)
        except Exception as e:
            logger.error(
                f"[purge] Failed to analyze affected graph elements for {doc_id}: {e}"
            )
            raise Exception(f"Failed to analyze graph dependencies: {e}") from e

        # ---- 2. Classify entities/relations into delete vs rebuild ----
        try:
            for node_data in affected_nodes:
                node_label = node_data.get("entity_id")
                if not node_label:
                    continue

                existing_sources: list[str] = []
                graph_sources: list[str] = []
                if self.entity_chunks:
                    stored_chunks = await self.entity_chunks.get_by_id(node_label)
                    if stored_chunks and isinstance(stored_chunks, dict):
                        existing_sources = [
                            chunk_id
                            for chunk_id in stored_chunks.get("chunk_ids", [])
                            if chunk_id
                        ]

                if node_data.get("source_id"):
                    graph_sources = [
                        chunk_id
                        for chunk_id in node_data["source_id"].split(GRAPH_FIELD_SEP)
                        if chunk_id
                    ]

                if not existing_sources:
                    existing_sources = graph_sources

                if not existing_sources:
                    entities_to_delete.add(node_label)
                    entity_chunk_updates[node_label] = []
                    continue

                remaining_sources = subtract_source_ids(existing_sources, chunk_ids)
                graph_references_deleted_chunks = bool(
                    graph_sources and set(graph_sources) & chunk_ids_set
                )

                if not remaining_sources:
                    entities_to_delete.add(node_label)
                    entity_chunk_updates[node_label] = []
                elif (
                    remaining_sources != existing_sources
                    or graph_references_deleted_chunks
                ):
                    entities_to_rebuild[node_label] = remaining_sources
                    entity_chunk_updates[node_label] = remaining_sources

            async with pipeline_status_lock:
                log_message = (
                    f"[purge] {doc_id}: {len(entities_to_rebuild)} entity(ies) "
                    f"to rebuild, {len(entities_to_delete)} to delete"
                )
                logger.info(log_message)
                pipeline_status["latest_message"] = log_message
                pipeline_status["history_messages"].append(log_message)

            for edge_data in affected_edges:
                src = edge_data.get("source")
                tgt = edge_data.get("target")
                if not src or not tgt or "source_id" not in edge_data:
                    continue

                edge_tuple = tuple(sorted((src, tgt)))
                if (
                    edge_tuple in relationships_to_delete
                    or edge_tuple in relationships_to_rebuild
                ):
                    continue

                existing_sources = []
                graph_sources = []
                if self.relation_chunks:
                    storage_key = make_relation_chunk_key(src, tgt)
                    stored_chunks = await self.relation_chunks.get_by_id(storage_key)
                    if stored_chunks and isinstance(stored_chunks, dict):
                        existing_sources = [
                            chunk_id
                            for chunk_id in stored_chunks.get("chunk_ids", [])
                            if chunk_id
                        ]

                if edge_data.get("source_id"):
                    graph_sources = [
                        chunk_id
                        for chunk_id in edge_data["source_id"].split(GRAPH_FIELD_SEP)
                        if chunk_id
                    ]

                if not existing_sources:
                    existing_sources = graph_sources

                if not existing_sources:
                    relationships_to_delete.add(edge_tuple)
                    relation_chunk_updates[edge_tuple] = []
                    continue

                remaining_sources = subtract_source_ids(existing_sources, chunk_ids)
                graph_references_deleted_chunks = bool(
                    graph_sources and set(graph_sources) & chunk_ids_set
                )

                if not remaining_sources:
                    relationships_to_delete.add(edge_tuple)
                    relation_chunk_updates[edge_tuple] = []
                elif (
                    remaining_sources != existing_sources
                    or graph_references_deleted_chunks
                ):
                    relationships_to_rebuild[edge_tuple] = remaining_sources
                    relation_chunk_updates[edge_tuple] = remaining_sources

            async with pipeline_status_lock:
                log_message = (
                    f"[purge] {doc_id}: {len(relationships_to_rebuild)} relation(s) "
                    f"to rebuild, {len(relationships_to_delete)} to delete"
                )
                logger.info(log_message)
                pipeline_status["latest_message"] = log_message
                pipeline_status["history_messages"].append(log_message)

            # Update entity/relation chunk-tracking with the remaining sources.
            current_time = int(time.time())
            if entity_chunk_updates and self.entity_chunks:
                entity_upsert_payload = {}
                for entity_name, remaining in entity_chunk_updates.items():
                    if not remaining:
                        continue
                    entity_upsert_payload[entity_name] = {
                        "chunk_ids": remaining,
                        "count": len(remaining),
                        "updated_at": current_time,
                    }
                if entity_upsert_payload:
                    await self.entity_chunks.upsert(entity_upsert_payload)

            if relation_chunk_updates and self.relation_chunks:
                relation_upsert_payload = {}
                for edge_tuple, remaining in relation_chunk_updates.items():
                    if not remaining:
                        continue
                    storage_key = make_relation_chunk_key(*edge_tuple)
                    relation_upsert_payload[storage_key] = {
                        "chunk_ids": remaining,
                        "count": len(remaining),
                        "updated_at": current_time,
                    }
                if relation_upsert_payload:
                    await self.relation_chunks.upsert(relation_upsert_payload)
        except Exception as e:
            logger.error(
                f"[purge] Failed to process graph analysis results for {doc_id}: {e}"
            )
            raise Exception(f"Failed to process graph dependencies: {e}") from e

        # ---- 3. Delete chunks themselves ----
        try:
            await self.chunks_vdb.delete(chunk_ids)
            await self.text_chunks.delete(chunk_ids)
            async with pipeline_status_lock:
                log_message = (
                    f"[purge] {doc_id}: deleted {len(chunk_ids)} chunk(s) from storage"
                )
                logger.info(log_message)
                pipeline_status["latest_message"] = log_message
                pipeline_status["history_messages"].append(log_message)
        except Exception as e:
            logger.error(f"[purge] Failed to delete chunks for {doc_id}: {e}")
            raise Exception(f"Failed to delete document chunks: {e}") from e

        # ---- 4. Delete relationships with no remaining sources ----
        if relationships_to_delete:
            try:
                rel_ids_to_delete = []
                for src, tgt in relationships_to_delete:
                    rel_ids_to_delete.extend(
                        [
                            compute_mdhash_id(src + tgt, prefix="rel-"),
                            compute_mdhash_id(tgt + src, prefix="rel-"),
                        ]
                    )
                await self.relationships_vdb.delete(rel_ids_to_delete)
                await self.chunk_entity_relation_graph.remove_edges(
                    list(relationships_to_delete)
                )
                if self.relation_chunks:
                    relation_storage_keys = [
                        make_relation_chunk_key(src, tgt)
                        for src, tgt in relationships_to_delete
                    ]
                    await self.relation_chunks.delete(relation_storage_keys)
                async with pipeline_status_lock:
                    log_message = (
                        f"[purge] {doc_id}: deleted "
                        f"{len(relationships_to_delete)} relation(s)"
                    )
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    pipeline_status["history_messages"].append(log_message)
            except Exception as e:
                logger.error(
                    f"[purge] Failed to delete relationships for {doc_id}: {e}"
                )
                raise Exception(f"Failed to delete relationships: {e}") from e

        # ---- 5. Delete entities with no remaining sources ----
        if entities_to_delete:
            try:
                nodes_edges_dict = (
                    await self.chunk_entity_relation_graph.get_nodes_edges_batch(
                        list(entities_to_delete)
                    )
                )

                edges_to_delete: set[tuple[str, str]] = set()
                for entity, edges in nodes_edges_dict.items():
                    if edges:
                        for src, tgt in edges:
                            edges_to_delete.add(tuple(sorted((src, tgt))))

                if edges_to_delete:
                    rel_ids_to_delete = []
                    for src, tgt in edges_to_delete:
                        rel_ids_to_delete.extend(
                            [
                                compute_mdhash_id(src + tgt, prefix="rel-"),
                                compute_mdhash_id(tgt + src, prefix="rel-"),
                            ]
                        )
                    await self.relationships_vdb.delete(rel_ids_to_delete)
                    if self.relation_chunks:
                        relation_storage_keys = [
                            make_relation_chunk_key(src, tgt)
                            for src, tgt in edges_to_delete
                        ]
                        await self.relation_chunks.delete(relation_storage_keys)
                    logger.info(
                        f"[purge] {doc_id}: cleaned {len(edges_to_delete)} residual "
                        f"edge(s) from VDB and chunk-tracking storage"
                    )

                await self.chunk_entity_relation_graph.remove_nodes(
                    list(entities_to_delete)
                )

                entity_vdb_ids = [
                    compute_mdhash_id(entity, prefix="ent-")
                    for entity in entities_to_delete
                ]
                await self.entities_vdb.delete(entity_vdb_ids)

                if self.entity_chunks:
                    await self.entity_chunks.delete(list(entities_to_delete))

                async with pipeline_status_lock:
                    log_message = (
                        f"[purge] {doc_id}: deleted "
                        f"{len(entities_to_delete)} entity(ies)"
                    )
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    pipeline_status["history_messages"].append(log_message)
            except Exception as e:
                logger.error(f"[purge] Failed to delete entities for {doc_id}: {e}")
                raise Exception(f"Failed to delete entities: {e}") from e

        # ---- 6. Persist pre-rebuild changes ----
        # Use plain _insert_done (no discard-on-failure): the pending buffer
        # here holds DELETES, which are not regenerable by reprocessing. On a
        # flush failure they must stay buffered for a later retry, not be
        # discarded (see _insert_done_with_cleanup docstring).
        try:
            await self._insert_done()
        except Exception as e:
            logger.error(f"[purge] Failed to persist pre-rebuild changes: {e}")
            raise Exception(f"Failed to persist pre-rebuild changes: {e}") from e

        # ---- 7. Rebuild entities/relations that still have remaining sources ----
        if entities_to_rebuild or relationships_to_rebuild:
            try:
                await rebuild_knowledge_from_chunks(
                    entities_to_rebuild=entities_to_rebuild,
                    relationships_to_rebuild=relationships_to_rebuild,
                    knowledge_graph_inst=self.chunk_entity_relation_graph,
                    entities_vdb=self.entities_vdb,
                    relationships_vdb=self.relationships_vdb,
                    text_chunks_storage=self.text_chunks,
                    llm_response_cache=self.llm_response_cache,
                    global_config=self._build_global_config(),
                    pipeline_status=pipeline_status,
                    pipeline_status_lock=pipeline_status_lock,
                    entity_chunks_storage=self.entity_chunks,
                    relation_chunks_storage=self.relation_chunks,
                )
            except Exception as e:
                logger.error(f"[purge] Failed to rebuild knowledge from chunks: {e}")
                raise Exception(f"Failed to rebuild knowledge graph: {e}") from e

        # ---- 8. Delete per-doc full_entities / full_relations index rows ----
        try:
            await self.full_entities.delete([doc_id])
            await self.full_relations.delete([doc_id])
        except Exception as e:
            logger.error(
                f"[purge] Failed to delete full_entities/full_relations rows for {doc_id}: {e}"
            )
            raise Exception(
                f"Failed to delete from full_entities/full_relations: {e}"
            ) from e

    async def adelete_by_doc_id(
        self, doc_id: str, delete_llm_cache: bool = False
    ) -> DeletionResult:
        """删除文档及其所有相关数据（文本块、图谱元素、缓存等）

        【这是 LightRAG 中最复杂的删除操作】
        删除一个文档不仅仅是删除文档本身，还需要清理它产生的所有衍生数据：
        - 文本块（chunks）：文档被分割成的多个小片段
        - 实体（entities）：从文档中提取的人名、地名、组织等
        - 关系（relationships）：实体之间的联系
        - 向量嵌入（embeddings）：用于相似度搜索的数值表示
        - LLM 缓存：提取实体/关系时的 LLM 响应缓存

        【并发控制设计】
        为防止数据损坏，此函数实现了基于管道的并发控制：
        1. 单文档删除：获取管道独占权，防止其他删除并发执行
        2. 批量删除：加入已有的删除队列，共享管道权限

        【删除流程（11 个步骤）】
        1. 获取文档状态和相关数据
        2. 获取文本块 ID 列表
        3. 收集 LLM 缓存 ID
        4. 分析受影响的实体和关系
        5. 删除文本块
        6. 删除无剩余来源的关系
        7. 删除无剩余来源的实体
        8. 持久化图变更
        9. 重建仍有剩余来源的实体/关系
        10. 删除 LLM 缓存（可选）
        11. 删除文档记录和状态

        参数:
            doc_id: 要删除的文档唯一标识符
            delete_llm_cache: 是否删除关联的 LLM 提取缓存（默认 False）

        返回:
            DeletionResult: 删除结果对象，包含:
            - status: "success"/"not_found"/"not_allowed"/"fail"
            - doc_id: 文档 ID
            - message: 操作结果摘要
            - status_code: HTTP 状态码（200/404/403/500）
            - file_path: 文档的文件路径
        """
        # Get pipeline status shared data and lock for validation
        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=self.workspace
        )
        pipeline_status_lock = get_namespace_lock(
            "pipeline_status", workspace=self.workspace
        )

        # Track whether WE acquired the pipeline
        we_acquired_pipeline = False

        # Check and acquire pipeline if needed
        async with pipeline_status_lock:
            if not pipeline_status.get("busy", False):
                # Pipeline is idle - WE acquire it for this deletion
                we_acquired_pipeline = True
                pipeline_status.update(
                    {
                        "busy": True,
                        "job_name": "Single document deletion",
                        "job_start": datetime.now(timezone.utc).isoformat(),
                        "docs": 1,
                        "batchs": 1,
                        "cur_batch": 0,
                        "request_pending": False,
                        "cancellation_requested": False,
                        "latest_message": f"Starting deletion for document: {doc_id}",
                    }
                )
                # Initialize history messages
                pipeline_status["history_messages"][:] = [
                    f"Starting deletion for document: {doc_id}"
                ]
            else:
                # Pipeline already busy - verify it's a deletion job
                job_name = pipeline_status.get("job_name", "").lower()
                if not job_name.startswith("deleting") or "document" not in job_name:
                    return DeletionResult(
                        status="not_allowed",
                        doc_id=doc_id,
                        message=f"Deletion not allowed: current job '{pipeline_status.get('job_name')}' is not a document deletion job",
                        status_code=403,
                        file_path=None,
                    )
                # Pipeline is busy with deletion - proceed without acquiring

        deletion_operations_started = False
        deletion_fully_completed = False
        in_final_delete_stage = False
        original_exception = None
        doc_llm_cache_ids: list[str] = []
        deletion_stage = "initializing"
        doc_status_data: dict[str, Any] | None = None
        file_path: str | None = None

        async with pipeline_status_lock:
            log_message = f"Starting deletion process for document {doc_id}"
            logger.info(log_message)
            pipeline_status["latest_message"] = log_message
            pipeline_status["history_messages"].append(log_message)

        try:
            # 1. Get the document status and related data
            doc_status_data = await self.doc_status.get_by_id(doc_id)
            if not doc_status_data:
                logger.warning(f"Document {doc_id} not found")
                return DeletionResult(
                    status="not_found",
                    doc_id=doc_id,
                    message=f"Document {doc_id} not found.",
                    status_code=404,
                    file_path="",
                )
            file_path = doc_status_data.get("file_path")

            # Check document status and log warning for non-completed documents
            raw_status = doc_status_data.get("status")
            try:
                doc_status = DocStatus(raw_status)
            except ValueError:
                doc_status = raw_status

            if doc_status != DocStatus.PROCESSED:
                if doc_status == DocStatus.PENDING:
                    warning_msg = (
                        f"Deleting {doc_id} {file_path}(previous status: PENDING)"
                    )
                elif doc_status == DocStatus.PROCESSING:
                    warning_msg = (
                        f"Deleting {doc_id} {file_path}(previous status: PROCESSING)"
                    )
                elif doc_status == DocStatus.PREPROCESSED:
                    warning_msg = (
                        f"Deleting {doc_id} {file_path}(previous status: PREPROCESSED)"
                    )
                elif doc_status == DocStatus.FAILED:
                    warning_msg = (
                        f"Deleting {doc_id} {file_path}(previous status: FAILED)"
                    )
                else:
                    status_text = (
                        doc_status.value
                        if isinstance(doc_status, DocStatus)
                        else str(doc_status)
                    )
                    warning_msg = (
                        f"Deleting {doc_id} {file_path}(previous status: {status_text})"
                    )
                logger.info(warning_msg)
                # Update pipeline status for monitoring
                async with pipeline_status_lock:
                    pipeline_status["latest_message"] = warning_msg
                    pipeline_status["history_messages"].append(warning_msg)

            # 2. Get chunk IDs from document status
            metadata = doc_status_data.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            metadata_cache_ids = normalize_string_list(
                metadata.get("deletion_llm_cache_ids", []),
                context=f"doc {doc_id} metadata.deletion_llm_cache_ids",
            )
            # Order-preserving dedup so chunk_ids stays a list and satisfies the
            # storage delete contract (``delete(ids: list[str])``); a set view is
            # built below for membership/intersection checks.
            chunk_ids = list(
                dict.fromkeys(
                    normalize_string_list(
                        doc_status_data.get("chunks_list", []),
                        context=f"doc {doc_id} chunks_list",
                    )
                )
            )
            chunk_ids_set = set(chunk_ids)

            if not chunk_ids:
                logger.warning(f"No chunks found for document {doc_id}")
                # Mark that deletion operations have started
                deletion_operations_started = True

                # A prior failed deletion may have collected LLM cache IDs before the
                # chunks were removed. If delete_llm_cache is requested and persisted IDs
                # exist, clean them up now before removing the doc/status entries.
                if delete_llm_cache and metadata_cache_ids:
                    if not self.llm_response_cache:
                        no_cache_msg = (
                            f"Cannot delete LLM cache for document {doc_id}: "
                            "cache storage is unavailable"
                        )
                        logger.error(no_cache_msg)
                        async with pipeline_status_lock:
                            pipeline_status["latest_message"] = no_cache_msg
                            pipeline_status["history_messages"].append(no_cache_msg)
                        raise Exception(no_cache_msg)
                    try:
                        deletion_stage = "delete_llm_cache"
                        await self.llm_response_cache.delete(metadata_cache_ids)
                        remaining_cache_ids = await self._get_existing_llm_cache_ids(
                            metadata_cache_ids
                        )
                        if remaining_cache_ids:
                            raise Exception(
                                f"{len(remaining_cache_ids)} LLM cache entries still exist after delete"
                            )
                        logger.info(
                            "Cleaned up %d LLM cache entries from prior attempt for document %s",
                            len(metadata_cache_ids),
                            doc_id,
                        )
                    except Exception as cache_err:
                        raise Exception(
                            f"Failed to delete LLM cache for document {doc_id}: {cache_err}"
                        ) from cache_err

                try:
                    # Still need to delete the doc status and full doc.
                    # Delete doc_status first: if full_docs.delete fails on retry, the
                    # doc_status record is already gone so the retry finds no record and
                    # treats the document as already deleted rather than creating a zombie.
                    deletion_stage = "delete_doc_entries"
                    await self.doc_status.delete([doc_id])
                    await self.full_docs.delete([doc_id])
                except Exception as e:
                    logger.error(
                        f"Failed to delete document {doc_id} with no chunks: {e}"
                    )
                    raise Exception(f"Failed to delete document entry: {e}") from e

                async with pipeline_status_lock:
                    log_message = (
                        f"Document deleted without associated chunks: {doc_id}"
                    )
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    pipeline_status["history_messages"].append(log_message)

                deletion_fully_completed = True
                return DeletionResult(
                    status="success",
                    doc_id=doc_id,
                    message=log_message,
                    status_code=200,
                    file_path=file_path,
                )

            # Mark that deletion operations have started
            deletion_operations_started = True

            if chunk_ids:
                # Always collect/persist cache IDs for chunk-backed documents, even when
                # this call does not request cache deletion. If a delete fails after the
                # chunks/graph have already been removed, a later retry may turn on
                # delete_llm_cache=True, and doc_status metadata is then the only durable
                # place left to recover the cache keys for cleanup.
                deletion_stage = "collect_llm_cache"
                doc_llm_cache_ids = list(metadata_cache_ids)
                if not self.text_chunks:
                    logger.info(
                        "Skipping LLM cache id collection for document %s because text chunk storage is unavailable",
                        doc_id,
                    )
                else:
                    try:
                        chunk_data_list = await self.text_chunks.get_by_ids(chunk_ids)
                        seen_cache_ids: set[str] = set(doc_llm_cache_ids)
                        for chunk_data in chunk_data_list:
                            if not chunk_data or not isinstance(chunk_data, dict):
                                continue
                            cache_ids = chunk_data.get("llm_cache_list", [])
                            if not isinstance(cache_ids, list):
                                continue
                            for cache_id in cache_ids:
                                if (
                                    isinstance(cache_id, str)
                                    and cache_id
                                    and cache_id not in seen_cache_ids
                                ):
                                    doc_llm_cache_ids.append(cache_id)
                                    seen_cache_ids.add(cache_id)
                    except Exception as cache_collect_error:
                        logger.error(
                            "Failed to collect LLM cache ids for document %s: %s",
                            doc_id,
                            cache_collect_error,
                        )
                        raise Exception(
                            f"Failed to collect LLM cache ids for document {doc_id}: {cache_collect_error}"
                        ) from cache_collect_error

                if doc_llm_cache_ids:
                    try:
                        doc_status_data = await self._update_delete_retry_state(
                            doc_id,
                            doc_status_data,
                            deletion_stage=deletion_stage,
                            doc_llm_cache_ids=doc_llm_cache_ids,
                            failed=False,
                        )
                    except Exception as status_write_error:
                        logger.error(
                            "Failed to persist LLM cache IDs for document %s to retry state: %s",
                            doc_id,
                            status_write_error,
                        )
                        # Describe whether this is a fresh attempt or a retry so
                        # operators can tell whether prior partial deletions exist.
                        attempt_context = (
                            "retry — prior partial deletions may exist"
                            if metadata_cache_ids
                            else "deletion not yet started"
                        )
                        raise Exception(
                            f"Failed to persist LLM cache IDs for document {doc_id} "
                            f"({attempt_context}): {status_write_error}"
                        ) from status_write_error
                    logger.info(
                        "Collected %d LLM cache entries for document %s",
                        len(doc_llm_cache_ids),
                        doc_id,
                    )
                else:
                    logger.info("No LLM cache entries found for document %s", doc_id)

            # 4. Analyze entities and relationships that will be affected
            entities_to_delete = set()
            entities_to_rebuild = {}  # entity_name -> remaining chunk id list
            relationships_to_delete = set()
            relationships_to_rebuild = {}  # (src, tgt) -> remaining chunk id list
            entity_chunk_updates: dict[str, list[str]] = {}
            relation_chunk_updates: dict[tuple[str, str], list[str]] = {}

            try:
                deletion_stage = "analyze_graph_dependencies"
                # Get affected entities and relations from full_entities and full_relations storage
                doc_entities_data = await self.full_entities.get_by_id(doc_id)
                doc_relations_data = await self.full_relations.get_by_id(doc_id)

                affected_nodes = []
                affected_edges = []

                # Get entity data from graph storage using entity names from full_entities
                if doc_entities_data and "entity_names" in doc_entities_data:
                    entity_names = doc_entities_data["entity_names"]
                    # get_nodes_batch returns dict[str, dict], need to convert to list[dict]
                    nodes_dict = await self.chunk_entity_relation_graph.get_nodes_batch(
                        entity_names
                    )
                    for entity_name in entity_names:
                        node_data = nodes_dict.get(entity_name)
                        if node_data:
                            # Ensure compatibility with existing logic that expects "id" field
                            if "id" not in node_data:
                                node_data["id"] = entity_name
                            affected_nodes.append(node_data)

                # Get relation data from graph storage using relation pairs from full_relations
                if doc_relations_data and "relation_pairs" in doc_relations_data:
                    relation_pairs = doc_relations_data["relation_pairs"]
                    edge_pairs_dicts = [
                        {"src": pair[0], "tgt": pair[1]} for pair in relation_pairs
                    ]
                    # get_edges_batch returns dict[tuple[str, str], dict], need to convert to list[dict]
                    edges_dict = await self.chunk_entity_relation_graph.get_edges_batch(
                        edge_pairs_dicts
                    )

                    for pair in relation_pairs:
                        src, tgt = pair[0], pair[1]
                        edge_key = (src, tgt)
                        edge_data = edges_dict.get(edge_key)
                        if edge_data:
                            # Ensure compatibility with existing logic that expects "source" and "target" fields
                            if "source" not in edge_data:
                                edge_data["source"] = src
                            if "target" not in edge_data:
                                edge_data["target"] = tgt
                            affected_edges.append(edge_data)

            except Exception as e:
                logger.error(f"Failed to analyze affected graph elements: {e}")
                raise Exception(f"Failed to analyze graph dependencies: {e}") from e

            try:
                # Process entities
                for node_data in affected_nodes:
                    node_label = node_data.get("entity_id")
                    if not node_label:
                        continue

                    existing_sources: list[str] = []
                    graph_sources: list[str] = []
                    if self.entity_chunks:
                        stored_chunks = await self.entity_chunks.get_by_id(node_label)
                        if stored_chunks and isinstance(stored_chunks, dict):
                            existing_sources = [
                                chunk_id
                                for chunk_id in stored_chunks.get("chunk_ids", [])
                                if chunk_id
                            ]

                    if node_data.get("source_id"):
                        graph_sources = [
                            chunk_id
                            for chunk_id in node_data["source_id"].split(
                                GRAPH_FIELD_SEP
                            )
                            if chunk_id
                        ]

                    if not existing_sources:
                        existing_sources = graph_sources

                    if not existing_sources:
                        # No chunk references means this entity should be deleted
                        entities_to_delete.add(node_label)
                        entity_chunk_updates[node_label] = []
                        continue

                    remaining_sources = subtract_source_ids(existing_sources, chunk_ids)
                    # `existing_sources` comes from chunk-tracking storage when available, but
                    # graph `source_id` can still be stale after a failed prior delete. If the
                    # graph still references any chunk being deleted in this attempt, force a
                    # rebuild/delete so the graph metadata gets synchronized instead of being
                    # left untouched with orphaned source references.
                    graph_references_deleted_chunks = bool(
                        graph_sources and set(graph_sources) & chunk_ids_set
                    )

                    if not remaining_sources:
                        entities_to_delete.add(node_label)
                        entity_chunk_updates[node_label] = []
                    elif (
                        remaining_sources != existing_sources
                        or graph_references_deleted_chunks
                    ):
                        entities_to_rebuild[node_label] = remaining_sources
                        entity_chunk_updates[node_label] = remaining_sources
                    else:
                        logger.info(f"Untouch entity: {node_label}")

                async with pipeline_status_lock:
                    log_message = f"Found {len(entities_to_rebuild)} affected entities"
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    pipeline_status["history_messages"].append(log_message)

                # Process relationships
                for edge_data in affected_edges:
                    # source target is not in normalize order in graph db property
                    src = edge_data.get("source")
                    tgt = edge_data.get("target")

                    if not src or not tgt or "source_id" not in edge_data:
                        continue

                    edge_tuple = tuple(sorted((src, tgt)))
                    if (
                        edge_tuple in relationships_to_delete
                        or edge_tuple in relationships_to_rebuild
                    ):
                        continue

                    existing_sources: list[str] = []
                    graph_sources: list[str] = []
                    if self.relation_chunks:
                        storage_key = make_relation_chunk_key(src, tgt)
                        stored_chunks = await self.relation_chunks.get_by_id(
                            storage_key
                        )
                        if stored_chunks and isinstance(stored_chunks, dict):
                            existing_sources = [
                                chunk_id
                                for chunk_id in stored_chunks.get("chunk_ids", [])
                                if chunk_id
                            ]

                    if edge_data.get("source_id"):
                        graph_sources = [
                            chunk_id
                            for chunk_id in edge_data["source_id"].split(
                                GRAPH_FIELD_SEP
                            )
                            if chunk_id
                        ]

                    if not existing_sources:
                        existing_sources = graph_sources

                    if not existing_sources:
                        # No chunk references means this relationship should be deleted
                        relationships_to_delete.add(edge_tuple)
                        relation_chunk_updates[edge_tuple] = []
                        continue

                    remaining_sources = subtract_source_ids(existing_sources, chunk_ids)
                    # Same as the entity path above: even when relation chunk-tracking is already
                    # correct, the graph edge may still carry a stale `source_id` that mentions a
                    # chunk deleted in this attempt. Treat that as an affected relation so retry
                    # deletion can repair the graph metadata rather than skipping it as "untouched".
                    graph_references_deleted_chunks = bool(
                        graph_sources and set(graph_sources) & chunk_ids_set
                    )

                    if not remaining_sources:
                        relationships_to_delete.add(edge_tuple)
                        relation_chunk_updates[edge_tuple] = []
                    elif (
                        remaining_sources != existing_sources
                        or graph_references_deleted_chunks
                    ):
                        relationships_to_rebuild[edge_tuple] = remaining_sources
                        relation_chunk_updates[edge_tuple] = remaining_sources
                    else:
                        logger.info(f"Untouch relation: {edge_tuple}")

                async with pipeline_status_lock:
                    log_message = (
                        f"Found {len(relationships_to_rebuild)} affected relations"
                    )
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    pipeline_status["history_messages"].append(log_message)

                current_time = int(time.time())
                deletion_stage = "update_chunk_tracking"

                if entity_chunk_updates and self.entity_chunks:
                    entity_upsert_payload = {}
                    for entity_name, remaining in entity_chunk_updates.items():
                        if not remaining:
                            # Empty entities are deleted alongside graph nodes later
                            continue
                        entity_upsert_payload[entity_name] = {
                            "chunk_ids": remaining,
                            "count": len(remaining),
                            "updated_at": current_time,
                        }
                    if entity_upsert_payload:
                        await self.entity_chunks.upsert(entity_upsert_payload)

                if relation_chunk_updates and self.relation_chunks:
                    relation_upsert_payload = {}
                    for edge_tuple, remaining in relation_chunk_updates.items():
                        if not remaining:
                            # Empty relations are deleted alongside graph edges later
                            continue
                        storage_key = make_relation_chunk_key(*edge_tuple)
                        relation_upsert_payload[storage_key] = {
                            "chunk_ids": remaining,
                            "count": len(remaining),
                            "updated_at": current_time,
                        }

                    if relation_upsert_payload:
                        await self.relation_chunks.upsert(relation_upsert_payload)

            except Exception as e:
                logger.error(f"Failed to process graph analysis results: {e}")
                raise Exception(f"Failed to process graph dependencies: {e}") from e

            # Data integrity is ensured by allowing only one process to hold pipeline at a time（no graph db lock is needed anymore)

            # 5. Delete chunks from storage
            if chunk_ids:
                try:
                    deletion_stage = "delete_chunks"
                    await self.chunks_vdb.delete(chunk_ids)
                    await self.text_chunks.delete(chunk_ids)

                    async with pipeline_status_lock:
                        log_message = (
                            f"Successfully deleted {len(chunk_ids)} chunks from storage"
                        )
                        logger.info(log_message)
                        pipeline_status["latest_message"] = log_message
                        pipeline_status["history_messages"].append(log_message)

                except Exception as e:
                    logger.error(f"Failed to delete chunks: {e}")
                    raise Exception(f"Failed to delete document chunks: {e}") from e

            # 6. Delete relationships that have no remaining sources
            if relationships_to_delete:
                try:
                    deletion_stage = "delete_relationships"
                    # Delete from relation vdb
                    rel_ids_to_delete = []
                    for src, tgt in relationships_to_delete:
                        rel_ids_to_delete.extend(
                            [
                                compute_mdhash_id(src + tgt, prefix="rel-"),
                                compute_mdhash_id(tgt + src, prefix="rel-"),
                            ]
                        )
                    await self.relationships_vdb.delete(rel_ids_to_delete)

                    # Delete from graph
                    await self.chunk_entity_relation_graph.remove_edges(
                        list(relationships_to_delete)
                    )

                    # Delete from relation_chunks storage
                    if self.relation_chunks:
                        relation_storage_keys = [
                            make_relation_chunk_key(src, tgt)
                            for src, tgt in relationships_to_delete
                        ]
                        await self.relation_chunks.delete(relation_storage_keys)

                    async with pipeline_status_lock:
                        log_message = f"Successfully deleted {len(relationships_to_delete)} relations"
                        logger.info(log_message)
                        pipeline_status["latest_message"] = log_message
                        pipeline_status["history_messages"].append(log_message)

                except Exception as e:
                    logger.error(f"Failed to delete relationships: {e}")
                    raise Exception(f"Failed to delete relationships: {e}") from e

            # 7. Delete entities that have no remaining sources
            if entities_to_delete:
                try:
                    deletion_stage = "delete_entities"
                    # Batch get all edges for entities to avoid N+1 query problem
                    nodes_edges_dict = (
                        await self.chunk_entity_relation_graph.get_nodes_edges_batch(
                            list(entities_to_delete)
                        )
                    )

                    # Debug: Check and log all edges before deleting nodes
                    edges_to_delete = set()
                    edges_still_exist = 0

                    for entity, edges in nodes_edges_dict.items():
                        if edges:
                            for src, tgt in edges:
                                # Normalize edge representation (sorted for consistency)
                                edge_tuple = tuple(sorted((src, tgt)))
                                edges_to_delete.add(edge_tuple)

                                if (
                                    src in entities_to_delete
                                    and tgt in entities_to_delete
                                ):
                                    logger.warning(
                                        f"Edge still exists: {src} <-> {tgt}"
                                    )
                                elif src in entities_to_delete:
                                    logger.warning(
                                        f"Edge still exists: {src} --> {tgt}"
                                    )
                                else:
                                    logger.warning(
                                        f"Edge still exists: {src} <-- {tgt}"
                                    )
                            edges_still_exist += 1

                    if edges_still_exist:
                        logger.warning(
                            f"⚠️ {edges_still_exist} entities still has edges before deletion"
                        )

                    # Clean residual edges from VDB and storage before deleting nodes
                    if edges_to_delete:
                        # Delete from relationships_vdb
                        rel_ids_to_delete = []
                        for src, tgt in edges_to_delete:
                            rel_ids_to_delete.extend(
                                [
                                    compute_mdhash_id(src + tgt, prefix="rel-"),
                                    compute_mdhash_id(tgt + src, prefix="rel-"),
                                ]
                            )
                        await self.relationships_vdb.delete(rel_ids_to_delete)

                        # Delete from relation_chunks storage
                        if self.relation_chunks:
                            relation_storage_keys = [
                                make_relation_chunk_key(src, tgt)
                                for src, tgt in edges_to_delete
                            ]
                            await self.relation_chunks.delete(relation_storage_keys)

                        logger.info(
                            f"Cleaned {len(edges_to_delete)} residual edges from VDB and chunk-tracking storage"
                        )

                    # Delete from graph (edges will be auto-deleted with nodes)
                    await self.chunk_entity_relation_graph.remove_nodes(
                        list(entities_to_delete)
                    )

                    # Delete from vector vdb
                    entity_vdb_ids = [
                        compute_mdhash_id(entity, prefix="ent-")
                        for entity in entities_to_delete
                    ]
                    await self.entities_vdb.delete(entity_vdb_ids)

                    # Delete from entity_chunks storage
                    if self.entity_chunks:
                        await self.entity_chunks.delete(list(entities_to_delete))

                    async with pipeline_status_lock:
                        log_message = (
                            f"Successfully deleted {len(entities_to_delete)} entities"
                        )
                        logger.info(log_message)
                        pipeline_status["latest_message"] = log_message
                        pipeline_status["history_messages"].append(log_message)

                except Exception as e:
                    logger.error(f"Failed to delete entities: {e}")
                    raise Exception(f"Failed to delete entities: {e}") from e

            # Persist changes to graph database before entity and relationship rebuild
            # Plain _insert_done: pending DELETES must be retained for retry on
            # failure, not discarded (see _insert_done_with_cleanup docstring).
            try:
                deletion_stage = "persist_pre_rebuild_changes"
                await self._insert_done()
            except Exception as e:
                logger.error(f"Failed to persist pre-rebuild changes: {e}")
                raise Exception(f"Failed to persist pre-rebuild changes: {e}") from e

            # 8. Rebuild entities and relationships from remaining chunks
            if entities_to_rebuild or relationships_to_rebuild:
                try:
                    deletion_stage = "rebuild_knowledge_graph"
                    await rebuild_knowledge_from_chunks(
                        entities_to_rebuild=entities_to_rebuild,
                        relationships_to_rebuild=relationships_to_rebuild,
                        knowledge_graph_inst=self.chunk_entity_relation_graph,
                        entities_vdb=self.entities_vdb,
                        relationships_vdb=self.relationships_vdb,
                        text_chunks_storage=self.text_chunks,
                        llm_response_cache=self.llm_response_cache,
                        global_config=self._build_global_config(),
                        pipeline_status=pipeline_status,
                        pipeline_status_lock=pipeline_status_lock,
                        entity_chunks_storage=self.entity_chunks,
                        relation_chunks_storage=self.relation_chunks,
                    )

                except Exception as e:
                    logger.error(f"Failed to rebuild knowledge from chunks: {e}")
                    raise Exception(f"Failed to rebuild knowledge graph: {e}") from e

            # 9. Delete LLM cache while the document status still exists so a failure
            # remains retryable via the same doc_id.
            log_message = f"Document {doc_id} successfully deleted"
            if delete_llm_cache and doc_llm_cache_ids:
                if not self.llm_response_cache:
                    log_message = (
                        f"Cannot delete LLM cache for document {doc_id}: "
                        "cache storage is unavailable"
                    )
                    logger.error(log_message)
                    async with pipeline_status_lock:
                        pipeline_status["latest_message"] = log_message
                        pipeline_status["history_messages"].append(log_message)
                    raise Exception(log_message)
                try:
                    deletion_stage = "delete_llm_cache"
                    await self.llm_response_cache.delete(doc_llm_cache_ids)
                    # Some storage implementations do not raise on delete errors and
                    # instead only log internally, so confirm the cache entries are
                    # actually gone before deleting the document/status records.
                    remaining_cache_ids = await self._get_existing_llm_cache_ids(
                        doc_llm_cache_ids
                    )
                    if remaining_cache_ids:
                        doc_llm_cache_ids = remaining_cache_ids
                        raise Exception(
                            f"{len(remaining_cache_ids)} LLM cache entries still exist after delete"
                        )
                    cache_log_message = f"Successfully deleted {len(doc_llm_cache_ids)} LLM cache entries for document {doc_id}"
                    logger.info(cache_log_message)
                    async with pipeline_status_lock:
                        pipeline_status["latest_message"] = cache_log_message
                        pipeline_status["history_messages"].append(cache_log_message)
                    log_message = cache_log_message
                except Exception as cache_delete_error:
                    log_message = (
                        f"Failed to delete LLM cache for document {doc_id}: "
                        f"{cache_delete_error}"
                    )
                    logger.error(log_message)
                    logger.error(traceback.format_exc())
                    async with pipeline_status_lock:
                        pipeline_status["latest_message"] = log_message
                        pipeline_status["history_messages"].append(log_message)
                    raise Exception(log_message) from cache_delete_error

            # 10. Delete from full_entities and full_relations storage
            try:
                deletion_stage = "delete_doc_graph_metadata"
                await self.full_entities.delete([doc_id])
                await self.full_relations.delete([doc_id])
            except Exception as e:
                logger.error(f"Failed to delete from full_entities/full_relations: {e}")
                raise Exception(
                    f"Failed to delete from full_entities/full_relations: {e}"
                ) from e

            # 11. Delete original document and status.
            # doc_status is deleted first so that if full_docs.delete fails, a retry
            # finds no doc_status record and treats the document as already gone,
            # rather than finding a doc_status that points to a missing full_docs entry.
            try:
                deletion_stage = "delete_doc_entries"
                in_final_delete_stage = True
                await self.doc_status.delete([doc_id])
                await self.full_docs.delete([doc_id])
            except Exception as e:
                logger.error(f"Failed to delete document and status: {e}")
                raise Exception(f"Failed to delete document and status: {e}") from e

            deletion_fully_completed = True
            return DeletionResult(
                status="success",
                doc_id=doc_id,
                message=log_message,
                status_code=200,
                file_path=file_path,
            )

        except Exception as e:
            original_exception = e
            error_message = f"Error while deleting document {doc_id}: {e}"
            logger.error(error_message)
            logger.error(traceback.format_exc())
            try:
                # Do not attempt to write retry state if doc_status was already deleted:
                # upsert would re-create the record as a zombie. All earlier stages still
                # have doc_status intact and can safely update it, even if some chunk/graph
                # data has already been removed.
                if doc_status_data is not None and not in_final_delete_stage:
                    doc_status_data = await self._update_delete_retry_state(
                        doc_id,
                        doc_status_data,
                        deletion_stage=deletion_stage,
                        doc_llm_cache_ids=doc_llm_cache_ids,
                        error_message=error_message,
                        failed=True,
                    )
            except Exception as status_update_error:
                logger.error(
                    "Failed to update deletion retry state for document %s: %s",
                    doc_id,
                    status_update_error,
                )
                logger.error(traceback.format_exc())
                error_message = (
                    f"{error_message}. Additionally, failed to persist retry state: "
                    f"{status_update_error}. Manual cleanup may be required."
                )
            return DeletionResult(
                status="fail",
                doc_id=doc_id,
                message=error_message,
                status_code=500,
                file_path=file_path,
            )

        finally:
            # ALWAYS ensure persistence if any deletion operations were started
            if deletion_operations_started:
                # Plain _insert_done: this finally reports the deletion as
                # successful after logging a persistence error, so discarding
                # pending DELETES here would drop them with no retry and leave
                # stale vectors/KV behind. Keep them buffered for a later flush.
                try:
                    await self._insert_done()
                except Exception as persistence_error:
                    persistence_error_msg = f"Failed to persist data after deletion attempt for {doc_id}: {persistence_error}"
                    logger.error(persistence_error_msg)
                    logger.error(traceback.format_exc())

                    if deletion_fully_completed:
                        # All deletion stages succeeded; the flush error is a post-cleanup
                        # concern. Do not override the success result already returned.
                        logger.error(
                            "Post-deletion persistence flush failed for %s, "
                            "but deletion completed successfully: %s",
                            doc_id,
                            persistence_error,
                        )
                    elif original_exception is None:
                        # Deletion stages were in-flight but the try-block return was never
                        # reached; treat the persistence failure as the primary error.
                        return DeletionResult(
                            status="fail",
                            doc_id=doc_id,
                            message=f"Deletion completed but failed to persist changes: {persistence_error}",
                            status_code=500,
                            file_path=file_path,
                        )
                    # If there was an original exception, log the persistence error but
                    # don't override it — the original error result was already returned.
            else:
                logger.debug(
                    f"No deletion operations were started for document {doc_id}, skipping persistence"
                )

            # Release pipeline only if WE acquired it
            if we_acquired_pipeline:
                async with pipeline_status_lock:
                    pipeline_status["busy"] = False
                    pipeline_status["cancellation_requested"] = False
                    completion_msg = (
                        f"Deletion process completed for document: {doc_id}"
                    )
                    pipeline_status["latest_message"] = completion_msg
                    pipeline_status["history_messages"].append(completion_msg)
                    logger.info(completion_msg)

    # ==================== 实体和关系的 CRUD 操作 ====================
    # 【CRUD 是什么？】
    # CRUD = Create(创建) + Read(读取) + Update(更新) + Delete(删除)
    # 这是对数据进行管理的四种基本操作

    async def adelete_by_entity(self, entity_name: str) -> DeletionResult:
        """异步删除实体及其所有关系

        【注意】删除实体会同时删除与之相关的所有关系（边）

        参数:
            entity_name: 要删除的实体名称

        返回:
            DeletionResult: 删除结果对象
        """
        # 延迟导入（避免循环引用）
        from lightrag.utils_graph import adelete_by_entity

        return await adelete_by_entity(
            self.chunk_entity_relation_graph,  # 知识图谱存储
            self.entities_vdb,                 # 实体向量库
            self.relationships_vdb,            # 关系向量库
            entity_name,                       # 实体名称
        )

    def delete_by_entity(self, entity_name: str) -> DeletionResult:
        """同步删除实体 - adelete_by_entity 的同步版本"""
        return _run_sync(
            lambda: self.adelete_by_entity(entity_name),
            sync_name="delete_by_entity",
            async_name="adelete_by_entity",
            owning_loop=self._owning_loop,
        )

    async def adelete_by_relation(
        self, source_entity: str, target_entity: str
    ) -> DeletionResult:
        """异步删除两个实体之间的关系

        参数:
            source_entity: 源实体名称
            target_entity: 目标实体名称

        返回:
            DeletionResult: 删除结果对象
        """
        from lightrag.utils_graph import adelete_by_relation

        return await adelete_by_relation(
            self.chunk_entity_relation_graph,
            self.relationships_vdb,
            source_entity,
            target_entity,
        )

    def delete_by_relation(
        self, source_entity: str, target_entity: str
    ) -> DeletionResult:
        """同步删除关系 - adelete_by_relation 的同步版本"""
        return _run_sync(
            lambda: self.adelete_by_relation(source_entity, target_entity),
            sync_name="delete_by_relation",
            async_name="adelete_by_relation",
            owning_loop=self._owning_loop,
        )

    # ==================== 状态查询和信息获取方法 ====================

    async def get_processing_status(self) -> dict[str, int]:
        """获取当前文档处理状态统计

        返回:
            dict: 各状态的文档数量，如 {"PENDING": 5, "PROCESSED": 10, "FAILED": 2}
        """
        return await self.doc_status.get_status_counts()

    async def aget_docs_by_track_id(
        self, track_id: str
    ) -> dict[str, DocProcessingStatus]:
        """根据跟踪 ID 获取文档

        【什么是 track_id？】
        track_id 是用于追踪一批相关文档的标识符，
        例如同一次上传操作的所有文档可以共享同一个 track_id。

        参数:
            track_id: 跟踪 ID

        返回:
            dict: 文档 ID 为键，状态对象为值的字典
        """
        return await self.doc_status.get_docs_by_track_id(track_id)

    async def get_entity_info(
        self, entity_name: str, include_vector_data: bool = False
    ) -> dict[str, str | None | dict[str, str]]:
        """获取实体的详细信息

        参数:
            entity_name: 要查询的实体名称
            include_vector_data: 已弃用。是否包含向量数据（现在向量库不再返回嵌入向量）

        返回:
            dict: 包含 {"entity_name", "source_id", "graph_data"} 的字典
        """
        from lightrag.utils_graph import get_entity_info

        return await get_entity_info(
            self.chunk_entity_relation_graph,
            self.entities_vdb,
            entity_name,
            include_vector_data,
        )

    async def get_relation_info(
        self, src_entity: str, tgt_entity: str, include_vector_data: bool = False
    ) -> dict[str, str | None | dict[str, str]]:
        """获取关系的详细信息

        参数:
            src_entity: 源实体名称
            tgt_entity: 目标实体名称
            include_vector_data: 已弃用。是否包含向量数据

        返回:
            dict: 包含 {"src_entity", "tgt_entity", "source_id", "graph_data"} 的字典
        """
        from lightrag.utils_graph import get_relation_info

        return await get_relation_info(
            self.chunk_entity_relation_graph,
            self.relationships_vdb,
            src_entity,
            tgt_entity,
            include_vector_data,
        )

    # ==================== 实体和关系的编辑方法 ====================

    async def aedit_entity(
        self,
        entity_name: str,
        updated_data: dict[str, str],
        allow_rename: bool = True,
        allow_merge: bool = False,
    ) -> dict[str, Any]:
        """异步编辑实体信息

        更新知识图谱中的实体信息，并重新生成向量嵌入。
        同时同步 entity_chunks_storage 和 relation_chunks_storage 的引用。

        参数:
            entity_name: 要编辑的实体名称
            updated_data: 更新的属性字典，如 {"description": "新描述", "entity_type": "新类型"}
            allow_rename: 是否允许重命名实体（默认 True）
            allow_merge: 重命名为已存在的名称时是否合并（默认 False）

        返回:
            dict: 更新后的实体信息
        """
        from lightrag.utils_graph import aedit_entity

        return await aedit_entity(
            self.chunk_entity_relation_graph,
            self.entities_vdb,
            self.relationships_vdb,
            entity_name,
            updated_data,
            allow_rename,
            allow_merge,
            self.entity_chunks,
            self.relation_chunks,
        )

    def edit_entity(
        self,
        entity_name: str,
        updated_data: dict[str, str],
        allow_rename: bool = True,
        allow_merge: bool = False,
    ) -> dict[str, Any]:
        """同步编辑实体 - aedit_entity 的同步版本"""
        return _run_sync(
            lambda: self.aedit_entity(
                entity_name, updated_data, allow_rename, allow_merge
            ),
            sync_name="edit_entity",
            async_name="aedit_entity",
            owning_loop=self._owning_loop,
        )

    async def aedit_relation(
        self, source_entity: str, target_entity: str, updated_data: dict[str, Any]
    ) -> dict[str, Any]:
        """异步编辑关系信息

        更新知识图谱中的关系（边）信息，并重新生成向量嵌入。

        参数:
            source_entity: 源实体名称
            target_entity: 目标实体名称
            updated_data: 更新的属性字典，如 {"description": "新描述", "keywords": "新关键词"}

        返回:
            dict: 更新后的关系信息
        """
        from lightrag.utils_graph import aedit_relation

        return await aedit_relation(
            self.chunk_entity_relation_graph,
            self.entities_vdb,
            self.relationships_vdb,
            source_entity,
            target_entity,
            updated_data,
            self.relation_chunks,
        )

    def edit_relation(
        self, source_entity: str, target_entity: str, updated_data: dict[str, Any]
    ) -> dict[str, Any]:
        """同步编辑关系 - aedit_relation 的同步版本"""
        return _run_sync(
            lambda: self.aedit_relation(source_entity, target_entity, updated_data),
            sync_name="edit_relation",
            async_name="aedit_relation",
            owning_loop=self._owning_loop,
        )

    # ==================== 实体和关系的创建方法 ====================

    async def acreate_entity(
        self, entity_name: str, entity_data: dict[str, Any]
    ) -> dict[str, Any]:
        """异步创建新实体

        在知识图谱中创建新实体，并添加到向量数据库。

        参数:
            entity_name: 新实体的名称
            entity_data: 实体属性字典，如 {"description": "描述", "entity_type": "类型"}

        返回:
            dict: 创建的实体信息
        """
        from lightrag.utils_graph import acreate_entity

        return await acreate_entity(
            self.chunk_entity_relation_graph,
            self.entities_vdb,
            self.relationships_vdb,
            entity_name,
            entity_data,
        )

    def create_entity(
        self, entity_name: str, entity_data: dict[str, Any]
    ) -> dict[str, Any]:
        """同步创建实体 - acreate_entity 的同步版本"""
        return _run_sync(
            lambda: self.acreate_entity(entity_name, entity_data),
            sync_name="create_entity",
            async_name="acreate_entity",
            owning_loop=self._owning_loop,
        )

    async def acreate_relation(
        self, source_entity: str, target_entity: str, relation_data: dict[str, Any]
    ) -> dict[str, Any]:
        """异步创建新关系

        在知识图谱中创建两个实体之间的关系（边），并添加到向量数据库。

        参数:
            source_entity: 源实体名称
            target_entity: 目标实体名称
            relation_data: 关系属性字典，如 {"description": "描述", "keywords": "关键词"}

        返回:
            dict: 创建的关系信息
        """
        from lightrag.utils_graph import acreate_relation

        return await acreate_relation(
            self.chunk_entity_relation_graph,
            self.entities_vdb,
            self.relationships_vdb,
            source_entity,
            target_entity,
            relation_data,
        )

    def create_relation(
        self, source_entity: str, target_entity: str, relation_data: dict[str, Any]
    ) -> dict[str, Any]:
        """同步创建关系 - acreate_relation 的同步版本"""
        return _run_sync(
            lambda: self.acreate_relation(source_entity, target_entity, relation_data),
            sync_name="create_relation",
            async_name="acreate_relation",
            owning_loop=self._owning_loop,
        )

    # ==================== 实体合并方法 ====================

    async def amerge_entities(
        self,
        source_entities: list[str],
        target_entity: str,
        merge_strategy: dict[str, str] = None,
        target_entity_data: dict[str, Any] = None,
    ) -> dict[str, Any]:
        """异步合并多个实体为一个实体

        【使用场景】
        当知识图谱中存在重复或相似的实体时，可以将它们合并。
        例如："北京"、"北京市"、"Beijing" 可以合并为一个实体。

        参数:
            source_entities: 要合并的源实体名称列表
            target_entity: 合并后的目标实体名称
            merge_strategy: 合并策略配置，如 {"description": "concatenate", "entity_type": "keep_first"}
                支持的策略:
                - "concatenate": 拼接所有值（用于文本字段）
                - "keep_first": 保留第一个非空值
                - "keep_last": 保留最后一个非空值
                - "join_unique": 连接所有唯一值
            target_entity_data: 目标实体的特定值，覆盖合并结果

        返回:
            dict: 合并后的实体信息
        """
        from lightrag.utils_graph import amerge_entities

        return await amerge_entities(
            self.chunk_entity_relation_graph,
            self.entities_vdb,
            self.relationships_vdb,
            source_entities,
            target_entity,
            merge_strategy,
            target_entity_data,
            self.entity_chunks,
            self.relation_chunks,
        )

    def merge_entities(
        self,
        source_entities: list[str],
        target_entity: str,
        merge_strategy: dict[str, str] = None,
        target_entity_data: dict[str, Any] = None,
    ) -> dict[str, Any]:
        """同步合并实体 - amerge_entities 的同步版本"""
        return _run_sync(
            lambda: self.amerge_entities(
                source_entities, target_entity, merge_strategy, target_entity_data
            ),
            sync_name="merge_entities",
            async_name="amerge_entities",
            owning_loop=self._owning_loop,
        )

    # ==================== 数据导出方法 ====================

    async def aexport_data(
        self,
        output_path: str,
        file_format: Literal["csv", "excel", "md", "txt"] = "csv",
        include_vector_data: bool = False,
    ) -> None:
        """异步导出所有实体、关系到文件

        【使用场景】
        将知识图谱中的数据导出为常见格式，便于分析或备份。

        参数:
            output_path: 输出文件路径（包含扩展名）
            file_format: 输出格式:
                - "csv": 逗号分隔值文件（可用 Excel 打开）
                - "excel": Microsoft Excel 文件（多工作表）
                - "md": Markdown 表格
                - "txt": 纯文本格式
            include_vector_data: 是否包含向量数据库的数据
        """
        from lightrag.utils import aexport_data as utils_aexport_data

        await utils_aexport_data(
            self.chunk_entity_relation_graph,
            self.entities_vdb,
            self.relationships_vdb,
            output_path,
            file_format,
            include_vector_data,
        )

    def export_data(
        self,
        output_path: str,
        file_format: Literal["csv", "excel", "md", "txt"] = "csv",
        include_vector_data: bool = False,
    ) -> None:
        """同步导出数据 - aexport_data 的同步版本"""
        _run_sync(
            lambda: self.aexport_data(output_path, file_format, include_vector_data),
            sync_name="export_data",
            async_name="aexport_data",
            owning_loop=self._owning_loop,
        )


# ==================== addon_params 属性设置 ====================
# 【为什么在类定义外部设置属性？】
# addon_params 在 dataclass 中声明为 InitVar（仅初始化变量），
# 这样用户可以通过 LightRAG(addon_params=...) 传入参数。
# InitVar 不会成为实例属性，所以这里用 property 来实现读写控制。
# property 将读取/写入路由到可观察的 _addon_params 存储，
# 这样当 addon_params 变化时可以触发相应的更新逻辑。
LightRAG.addon_params = property(  # type: ignore[attr-defined]
    LightRAG._get_addon_params,       # getter: 获取 addon_params
    LightRAG._set_runtime_addon_params,  # setter: 设置 addon_params
)
