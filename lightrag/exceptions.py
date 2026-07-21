"""
exceptions.py - LightRAG 自定义异常模块

【文件作用】
本文件定义了 LightRAG 中使用的所有自定义异常类。

【什么是异常？】
异常是程序运行时发生错误的信号。
当程序遇到无法继续执行的情况时，会"抛出"(raise)一个异常。
调用者可以用 try/except 语句"捕获"(catch)异常并处理它。

【异常继承结构】
Exception (基础异常)
├── APIStatusError (API 状态码错误 4xx/5xx)
│   ├── BadRequestError (400)
│   ├── AuthenticationError (401)
│   ├── PermissionDeniedError (403)
│   ├── NotFoundError (404)
│   ├── ConflictError (409)
│   ├── UnprocessableEntityError (422)
│   └── RateLimitError (429)
├── APIConnectionError (API 连接错误)
│   └── APITimeoutError (请求超时)
├── StorageNotInitializedError (存储未初始化)
├── PipelineNotInitializedError (管道未初始化)
├── PipelineCancelledException (管道被取消)
├── IndexFlushError (索引刷新失败)
├── ChunkTokenLimitExceededError (文本块超过 token 限制)
├── ChunkBlockMatchError (文本块匹配失败)
├── DataMigrationError (数据迁移失败)
└── MultimodalAnalysisError (多模态分析失败)
"""

# 启用延迟注解求值
from __future__ import annotations

# 导入 httpx - 现代 HTTP 客户端库（用于发送网络请求）
import httpx
# 导入 Literal 类型 - 限定值只能是特定的字面量
from typing import Literal


# ==================== API 状态码错误 ====================

class APIStatusError(Exception):
    """API 响应状态码为 4xx 或 5xx 时抛出的异常

    【什么是 HTTP 状态码？】
    - 2xx: 成功（如 200 OK）
    - 4xx: 客户端错误（如 404 未找到、429 请求太多）
    - 5xx: 服务器错误（如 500 内部错误）
    """

    response: httpx.Response   # 原始的 HTTP 响应对象
    status_code: int           # HTTP 状态码（如 400、404、429）
    request_id: str | None     # 请求 ID（用于跟踪问题，可能为 None）

    def __init__(
        self, message: str, *, response: httpx.Response, body: object | None
    ) -> None:
        """初始化 API 状态错误

        参数:
            message: 错误描述信息
            response: 原始的 httpx 响应对象
            body: 响应体（服务器返回的错误详情）
        """
        super().__init__(message)  # 调用父类 Exception 的初始化
        self.request = response.request      # 保存原始请求对象
        self.body = body                     # 保存响应体
        self.response = response             # 保存响应对象
        self.status_code = response.status_code  # 提取状态码
        self.request_id = response.headers.get("x-request-id")  # 从响应头提取请求 ID



class APIConnectionError(Exception):
    """API 连接错误 - 无法连接到服务器时抛出"""

    def __init__(
        self, *, message: str = "Connection error.", request: httpx.Request | None
    ) -> None:
        super().__init__(message)
        self.request = request  # 保存失败的请求对象（可能为 None）


# ==================== 具体 HTTP 状态码错误类 ====================
# 【什么是继承？】
# 继承允许子类拥有父类的所有功能，同时可以添加自己的特性。
# 以下类都继承自 APIStatusError，只是固定了 status_code 的值。

class BadRequestError(APIStatusError):
    """400 错误 - 请求格式不正确（服务器无法理解请求）"""
    status_code: Literal[400] = 400  # pyright: ignore[reportIncompatibleVariableOverride]


class AuthenticationError(APIStatusError):
    """401 错误 - 认证失败（API Key 无效或缺失）"""
    status_code: Literal[401] = 401  # pyright: ignore[reportIncompatibleVariableOverride]


class PermissionDeniedError(APIStatusError):
    """403 错误 - 权限不足（已认证但无权访问该资源）"""
    status_code: Literal[403] = 403  # pyright: ignore[reportIncompatibleVariableOverride]


class NotFoundError(APIStatusError):
    """404 错误 - 资源未找到（请求的 URL 不存在）"""
    status_code: Literal[404] = 404  # pyright: ignore[reportIncompatibleVariableOverride]


class ConflictError(APIStatusError):
    """409 错误 - 资源冲突（如重复创建同名资源）"""
    status_code: Literal[409] = 409  # pyright: ignore[reportIncompatibleVariableOverride]


class UnprocessableEntityError(APIStatusError):
    """422 错误 - 无法处理的实体（请求格式正确但语义错误）"""
    status_code: Literal[422] = 422  # pyright: ignore[reportIncompatibleVariableOverride]


class RateLimitError(APIStatusError):
    """429 错误 - 请求频率超限（发送了太多请求，需要等待）"""
    status_code: Literal[429] = 429  # pyright: ignore[reportIncompatibleVariableOverride]


class APITimeoutError(APIConnectionError):
    """请求超时错误 - 服务器在规定时间内没有响应"""

    def __init__(self, request: httpx.Request | None) -> None:
        super().__init__(message="Request timed out.", request=request)


# ==================== LightRAG 业务异常 ====================

class StorageNotInitializedError(RuntimeError):
    """存储未初始化错误

    【常见场景】
    用户忘记调用 await rag.initialize_storages() 就开始使用存储。
    这是 LightRAG 最常见的初始化错误。
    """

    def __init__(self, storage_type: str = "Storage"):
        super().__init__(
            f"{storage_type} not initialized. Please ensure proper initialization:\n"
            f"\n"
            f"  rag = LightRAG(...)\n"
            f"  await rag.initialize_storages()  # Required - auto-initializes pipeline_status\n"
            f"\n"
            f"See: https://github.com/HKUDS/LightRAG#important-initialization-requirements"
        )


class PipelineNotInitializedError(KeyError):
    """管道状态未初始化错误

    【常见场景】
    在 initialize_storages() 之前访问管道状态，
    或多工作空间设置中某个实例未正确初始化。
    """

    def __init__(self, namespace: str = ""):
        msg = (
            f"Pipeline namespace '{namespace}' not found.\n"
            f"\n"
            f"Pipeline status should be auto-initialized by initialize_storages().\n"
            f"If you see this error, please ensure:\n"
            f"\n"
            f"  1. You called await rag.initialize_storages()\n"
            f"  2. For multi-workspace setups, each LightRAG instance was properly initialized\n"
            f"\n"
            f"Standard initialization:\n"
            f"  rag = LightRAG(workspace='your_workspace')\n"
            f"  await rag.initialize_storages()  # Auto-initializes pipeline_status\n"
            f"\n"
            f"If you need manual control (advanced):\n"
            f"  from lightrag.kg.shared_storage import initialize_pipeline_status\n"
            f"  await initialize_pipeline_status(workspace='your_workspace')"
        )
        super().__init__(msg)


class PipelineCancelledException(Exception):
    """管道处理被用户取消时抛出的异常

    【场景】用户通过 API 取消了正在进行的文档处理任务。
    """

    def __init__(self, message: str = "User cancelled"):
        super().__init__(message)
        self.message = message


class IndexFlushError(Exception):
    """存储后端刷新缓冲索引操作失败时抛出的异常

    【什么是索引刷新？】
    为了提高性能，存储操作会先缓存在内存中，
    然后批量写入数据库（"刷新"）。
    如果刷新失败，管道会中止当前批次并报告可操作的原因。

    属性:
        storage_name: 存储驱动名称（如 "PGVectorStorage"）
        namespace: 命名空间（如 "entities"）
    """

    def __init__(self, storage_name: str, namespace: str, cause: BaseException):
        self.storage_name = storage_name
        self.namespace = namespace
        super().__init__(f"{storage_name}[{namespace}] index flush failed: {cause}")


class ChunkTokenLimitExceededError(ValueError):
    """文本块超过配置的 token 限制时抛出的异常

    【场景】某个文本块的 token 数超过了 chunk_token_size 配置值。
    这通常意味着分块器没有正确工作。
    """

    def __init__(
        self,
        chunk_tokens: int,
        chunk_token_limit: int,
        chunk_preview: str | None = None,
    ) -> None:
        preview = chunk_preview.strip() if chunk_preview else None
        truncated_preview = preview[:80] if preview else None
        preview_note = f" Preview: '{truncated_preview}'" if truncated_preview else ""
        message = (
            f"Chunk token length {chunk_tokens} exceeds chunk_token_size {chunk_token_limit}."
            f"{preview_note}"
        )
        super().__init__(message)
        self.chunk_tokens = chunk_tokens
        self.chunk_token_limit = chunk_token_limit
        self.chunk_preview = truncated_preview


class ChunkBlockMatchError(ValueError):
    """文本块无法在文档的 blocks.jsonl 中定位时抛出的异常

    【场景】Sidecar 回填时，需要将文本块映射回源块，
    如果找不到匹配的块，则标记文档为 FAILED。
    """

    def __init__(
        self,
        chunk_order_index: int,
        chunk_preview: str | None = None,
        blocks_path: str | None = None,
    ) -> None:
        preview = chunk_preview.strip() if chunk_preview else None
        truncated_preview = preview[:80] if preview else None
        preview_note = f" Preview: '{truncated_preview}'" if truncated_preview else ""
        path_note = f" (blocks: {blocks_path})" if blocks_path else ""
        message = (
            f"Chunk #{chunk_order_index} could not be located in the document "
            f"blocks during sidecar backfill.{preview_note}{path_note}"
        )
        super().__init__(message)
        self.chunk_order_index = chunk_order_index
        self.chunk_preview = truncated_preview
        self.blocks_path = blocks_path


class DataMigrationError(Exception):
    """数据从旧版集合/表迁移失败时抛出的异常"""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class MultimodalAnalysisError(RuntimeError):
    """多模态分析必须使当前文档失败时抛出的异常

    【场景】
    硬失败（缺少必需字段、模型不可用、sidecar 已标记 failure）
    会冒泡此异常，管道将文档标记为失败而非写入不可用的分析结果。
    """
