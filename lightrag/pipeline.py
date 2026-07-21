"""文档摄入管道混入类（Pipeline Mixin）

【文件作用】
这是 LightRAG 的文档处理管道模块，负责文档的解析、入队和提取流程。
它将文档处理逻辑从 lightrag.py 中分离出来，使主类专注于存储管理、查询和编辑。

【核心流程】
1. 文档入队（apipeline_enqueue_documents）：接收新文档，检查重复，写入状态
2. 文档处理（apipeline_process_enqueue_documents）：解析、分块、提取实体/关系
3. 错误处理（apipeline_process_error_documents）：重试失败的文档

【混入类模式】
本模块通过多重继承混入到 LightRAG 类中：
LightRAG → _RoleLLMMixin → _StorageMigrationMixin → _PipelineMixin → object
它依赖主类提供的属性/方法（如 self.full_docs、self.doc_status、self.tokenizer 等）。
"""

# 启用延迟注解求值（允许在类型提示中使用前向引用）
from __future__ import annotations

# 导入 asyncio - Python 异步编程核心库
import asyncio
# 导入 base64 - 用于 Base64 编码/解码（处理二进制文件）
import base64
# 导入 inspect - 用于检查函数签名（兼容旧版测试替身）
import inspect
# 导入 json - 用于解析和生成 JSON 数据
import json

# 导入 json_repair - 修复格式不正确的 JSON（LLM 输出有时不是标准 JSON）
import json_repair
# 导入 mimetypes - 用于根据文件扩展名推断 MIME 类型
import mimetypes
# 导入 os - 操作系统接口（文件操作、环境变量等）
import os
# 导入 re - 正则表达式库
import re
# 导入 time - 时间模块（用于时间戳和性能计时）
import time
# 导入 traceback - 用于获取详细的异常堆栈信息
import traceback
# 导入 dataclass 装饰器 - 用于创建数据类
from dataclasses import dataclass
# 导入日期时间工具
from datetime import datetime, timezone
# 导入 Path - 跨平台文件路径操作
from pathlib import Path
# 导入类型提示工具
from typing import Any

# 从基础模块导入文档状态相关类
from lightrag.base import DocProcessingStatus, DocStatus
# 从常量模块导入文档格式和目录名常量
from lightrag.constants import (
    FULL_DOCS_FORMAT_LIGHTRAG,       # LightRAG 文档格式
    FULL_DOCS_FORMAT_PENDING_PARSE,  # 待解析文档格式
    FULL_DOCS_FORMAT_RAW,            # 原始文档格式
    PARSED_DIR_NAME,                 # 解析结果目录名
)
# 从异常模块导入自定义异常
from lightrag.exceptions import (
    MultimodalAnalysisError,     # 多模态分析错误
    PipelineCancelledException,  # 管道取消异常
    IndexFlushError,             # 索引刷新错误
)
# 从共享存储导入命名空间工具（用于并发控制）
from lightrag.kg.shared_storage import get_namespace_data, get_namespace_lock
# 从 operate 模块导入合并函数
from lightrag.operate import merge_nodes_and_edges
# 从解析器模块导入解析上下文
from lightrag.parser.base import ParseContext
# 从解析器注册表导入工具
from lightrag.parser.registry import (
    get_parser,                  # 获取解析器实例
    parser_specs_snapshot,       # 解析器规格快照
    supported_parser_engines,    # 支持的解析引擎
    suffix_capabilities,         # 后缀能力映射
)
# 从解析器路由模块导入工具
from lightrag.parser.routing import (
    parser_suffix,                          # 解析器后缀
    resolve_file_parser_directives,         # 解析文件解析器指令
    resolve_stored_document_parser_engine,  # 解析存储文档的解析引擎
)
# 从工具模块导入各种辅助函数
from lightrag.utils import (
    CacheData,                    # 缓存数据类
    _serialize_cache_variant,     # 序列化缓存变体
    compute_args_hash,            # 计算参数哈希
    compute_mdhash_id,            # 计算 MD5 哈希 ID
    enforce_chunk_token_limit_before_embedding,  # 嵌入前强制文本块 token 限制
    generate_cache_key,           # 生成缓存键
    generate_track_id,            # 生成跟踪 ID
    get_content_summary,          # 获取内容摘要
    get_env_value,                # 获取环境变量值
    get_llm_cache_identity,       # 获取 LLM 缓存标识
    handle_cache,                 # 处理缓存读取
    logger,                       # 日志记录器
    repair_vlm_json_escape_damage_nested,  # 修复 VLM JSON 转义损坏
    sanitize_text_for_encoding,   # 清理文本以确保编码安全
    save_to_cache,                # 保存到缓存
    serialize_llm_cache_identity, # 序列化 LLM 缓存标识
    strip_control_characters,     # 去除控制字符
)
# 从管道工具模块导入辅助函数
from lightrag.utils_pipeline import (
    # 通过管道命名空间重新导出（解析器层通过 lightrag.pipeline.<name> 解析这些）
    archive_docx_source_after_full_docs_sync,  # noqa: F401  # 归档 docx 源文件
    parsed_artifact_dir_for,  # noqa: F401  # 获取解析产物目录
    archive_source_after_full_docs_sync,  # 同步后归档源文件
    build_chunks_dict_from_chunking_result,  # 从分块结果构建文本块字典
    chunk_fields_from_status_doc,  # 从状态文档获取文本块字段
    compute_text_content_hash,  # 计算文本内容哈希
    doc_status_field,  # 文档状态字段
    doc_status_parse_failure_fields,  # 解析失败字段
    doc_status_transition_metadata,  # 状态转换元数据
    get_duplicate_doc_by_content_hash,  # 按内容哈希查找重复文档
    get_existing_doc_by_content_hash,  # 按内容哈希查找现有文档
    get_existing_doc_by_file_basename,  # 按文件名查找现有文档
    has_known_document_source,  # 检查是否有已知文档来源
    input_dir_path,  # 输入目录路径
    normalize_document_file_path,  # 规范化文档文件路径
    doc_status_metadata_has_attempt_fields,  # 检查元数据是否有尝试字段
    doc_status_reset_metadata,  # 重置文档状态元数据
    read_source_file_basename,  # 读取源文件基本名
    resolve_doc_file_path,  # 解析文档文件路径
    resolve_doc_status_parse_engine,  # 解析文档状态解析引擎
    strip_lightrag_doc_prefix,  # 去除 LightRAG 文档前缀
)


# ==================== 模块级常量和辅助函数 ====================

# 管道认为“进行中或待处理”的文档状态
# 用于初始快照和每次 request_pending 继续后的重新获取
_INFLIGHT_DOC_STATUSES = (
    DocStatus.PROCESSING,  # 处理中
    DocStatus.FAILED,      # 失败（可重试）
    DocStatus.PENDING,     # 待处理
    DocStatus.PARSING,     # 解析中
    DocStatus.ANALYZING,   # 分析中（多模态）
)


def _call_source_file_resolver(
    owner: Any,
    file_path: str,
    *,
    source_file: str | None = None,
    parser_engine: str | None = None,
) -> str:
    """调用解析器源文件解析器（兼容旧版测试替身）

    【为什么需要兼容？】
    旧版测试替身可能不支持新的参数（source_file、parser_engine），
    本函数通过检查函数签名来决定是否传递这些参数。

    参数:
        owner: 拥有解析器的对象（通常是 LightRAG 实例）
        file_path: 文件路径
        source_file: 源文件路径（可选）
        parser_engine: 解析引擎名称（可选）

    返回:
        str: 解析后的源文件路径
    """
    resolver = owner._resolve_source_file_for_parser  # 获取解析器方法
    params = inspect.signature(resolver).parameters  # 检查函数签名
    # 检查是否支持 source_file 参数或 **kwargs
    supports_context = "source_file" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    if supports_context:
        # 新版：传递完整参数
        return resolver(
            file_path,
            source_file=source_file,
            parser_engine=parser_engine,
        )
    # 旧版：只传递文件路径
    return resolver(source_file or file_path)


# 向后兼容的源文件读取器（实现在 utils_pipeline 中）
_read_source_file = read_source_file_basename


# 分块方法选择器 → 方法标签的映射（用于日志和恢复路径）
_CHUNKING_METHOD_LABELS: dict[str, str] = {
    "F": "fixed_token",          # 固定 token 数分块
    "R": "recursive_character",  # 递归字符分块
    "V": "semantic_vector",      # 语义向量分块
    "P": "paragraph_semantic",   # 段落语义分块
}


# 分块参数日志键别名（将长键名缩短为短形式，使日志更易读）
_CHUNK_LOG_KEY_ALIASES: dict[str, str] = {
    "chunk_overlap_token_size": "overlap",    # 重叠 token 数
    "breakpoint_threshold_type": "break",     # 断点阈值类型
    "breakpoint_threshold_amount": "amount",  # 断点阈值量
    "buffer_size": "buf",                     # 缓冲区大小
    "split_by_character": "split_by",         # 按字符分割
    "split_by_character_only": "split_only",  # 仅按字符分割
    "separators": "seps",                     # 分隔符
    "sentence_split_regex": "regex",          # 句子分割正则
    "drop_references": "drop_rf",             # 丢弃引用
}


def _format_chunking_params(
    chunk_size: int,
    params: dict[str, Any],
) -> str:
    """格式化分块参数（用于日志和 doc_status.metadata['chunk_opts']）

    【输出示例】"size=1000, overlap=100, break='sentence'"

    参数:
        chunk_size: 文本块大小（token 数）
        params: 分块策略特定的参数

    返回:
        str: 格式化后的参数字符串
    """
    pieces = [f"size={chunk_size}"]
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, (list, dict, str)) and len(value) == 0:
            continue
        short = _CHUNK_LOG_KEY_ALIASES.get(key, key)
        pieces.append(
            f"{short}={value!r}" if isinstance(value, str) else f"{short}={value}"
        )
    return ", ".join(pieces)


@dataclass
class _BatchRunContext:
    """每批次共享状态（用于解析/分析/处理工作器管道）

    【为什么需要这个类？】
    将跨切面的句柄（管道状态、锁、队列、信号量）打包在一起，
    使工作器方法只需接受一个 ctx 参数，而不是 ~8 个单独的参数。

    【dataclass 装饰器】
    @dataclass 自动生成 __init__、__repr__ 等方法，
    简化数据类的创建。

    属性:
        pipeline_status: 管道状态字典（进度报告）
        pipeline_status_lock: 管道状态锁（防止并发修改）
        semaphore: 信号量（控制并发数）
        total_files: 总文件数
        parse_queues: 解析队列字典（每个解析引擎一个队列）
        parser_specs: 解析器规格快照（批次内不变）
        q_analyze: 分析队列（多模态分析）
        q_process: 处理队列（实体提取）
        processed_count: 已处理计数（在锁保护下读写）
    """

    pipeline_status: dict              # 管道状态字典
    pipeline_status_lock: Any          # 管道状态锁
    semaphore: asyncio.Semaphore       # 并发控制信号量
    total_files: int                   # 总文件数
    # 解析队列是动态的：每个 ParserSpec.queue_group 一个（至少有 "native"）
    parse_queues: dict[str, asyncio.Queue]  # 解析队列字典
    parser_specs: dict                 # 解析器规格快照
    q_analyze: asyncio.Queue           # 分析队列
    q_process: asyncio.Queue           # 处理队列
    processed_count: int = 0           # 已处理计数


class _PipelineMixin:
    """文档摄入管道混入类（为 LightRAG 提供文档处理方法）

    【混入类模式】
    本类设计为仅作为 LightRAG 的基类。
    它依赖 LightRAG 提供的属性（self.full_docs、self.doc_status、
    self.tokenizer、self.parser_*、self.workspace 等）和共享方法
    （self._insert_done / self._process_extract_entities）。

    【主要方法】
    - apipeline_enqueue_documents: 文档入队（接收新文档）
    - apipeline_process_enqueue_documents: 文档处理（解析、分块、提取）
    - apipeline_process_error_documents: 错误文档重试
    """

    # ============================================================
    # 公共文档摄入 API（入口点）
    # ============================================================

    async def apipeline_enqueue_documents(
        self,
        input: str | list[str],
        ids: list[str] | None = None,
        file_paths: str | list[str] | None = None,
        track_id: str | None = None,
        docs_format: str = FULL_DOCS_FORMAT_RAW,
        parse_engine: str | list[str] | None = None,
        process_options: str | list[str] | None = None,
        chunk_options: dict | list[dict] | None = None,
        from_scan: bool = False,
    ) -> str:
        """文档入队管道 - 接收新文档并加入处理队列

        【这是文档处理的第一步】
        工作流程：
        1. 验证/生成文档 ID（如果未提供，生成 MD5 哈希 ID）
        2. 去除重复内容
        3. 生成文档初始状态
        4. 过滤已处理的文档
        5. 将文档加入状态队列

        参数:
            input: 单个文档字符串或文档字符串列表（docs_format 为 pending_parse 时可为空）
            ids: 文档 ID 列表（如果提供，表示 SDK 直接插入路径）
            file_paths: 文件路径列表（用于引用）
            track_id: 跟踪 ID（用于监控处理状态）
            docs_format: "raw"（默认）或 "pending_parse"（延迟到解析工作器）
            parse_engine: 文件提取引擎
            process_options: 每个文档的处理选项字符串
            chunk_options: 每个文档的分块器参数快照
            from_scan: 是否来自扫描任务（True 时绕过某些并发限制）

        返回:
            str: 跟踪 ID（用于监控处理状态）

        异常:
            RuntimeError: 扫描正在进行（且 from_scan=False），或破坏性作业正在进行
        """
        # 【并发控制契约】
        # 入队可以与处理循环并发进行，因为：
        # (a) full_docs 在 doc_status 之前写入，一致性检查不会看到幽灵行
        # (b) 运行中的循环在每个批次后重新查询 doc_status
        # 但以下两种状态会阻止入队：
        #   * scanning_exclusive — 扫描任务在分类阶段，正在读取/修改 doc_status
        #   * destructive_busy — 清除/删除正在丢弃存储或删除输入文件
        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=self.workspace
        )
        pipeline_status_lock = get_namespace_lock(
            "pipeline_status", workspace=self.workspace
        )
        # 在锁保护下检查并发状态
        async with pipeline_status_lock:
            if not from_scan and pipeline_status.get("scanning_exclusive"):
                raise RuntimeError(
                    "Cannot enqueue while scan is classifying files; "
                    "wait for the classification phase to finish "
                    "before retrying."
                )
            if pipeline_status.get("destructive_busy"):
                raise RuntimeError(
                    "Cannot enqueue while pipeline is clearing or "
                    "deleting documents; wait for the running job to "
                    "finish before retrying."
                )

        # 如果未提供跟踪 ID，自动生成一个（格式如 "enqueue-20250101-abc123"）
        if track_id is None or track_id.strip() == "":
            track_id = generate_track_id("enqueue")
        # 【参数规范化】将单个值转换为列表（统一处理逻辑）
        # 例如：input="hello" → input=["hello"]
        if isinstance(input, str):
            input = [input]
        if isinstance(ids, str):
            ids = [ids]
        if isinstance(file_paths, str):
            file_paths = [file_paths]
        # 如果 parse_engine 是单个字符串，复制为与文档数量相同的列表
        if isinstance(parse_engine, str):
            parse_engine = [parse_engine] * len(input)
        if isinstance(process_options, str):
            process_options = [process_options] * len(input)
        if isinstance(chunk_options, dict):
            chunk_options = [chunk_options] * len(input)

        # 验证 file_paths 数量必须与文档数量一致
        if file_paths is not None:
            if isinstance(file_paths, str):
                file_paths = [file_paths]
            if len(file_paths) != len(input):
                raise ValueError(
                    "Number of file paths must match the number of documents"
                )
            file_paths = [
                path.strip() if isinstance(path, str) else "" for path in file_paths
            ]
            file_paths = [path if path else "unknown_source" for path in file_paths]
        else:
            file_paths = ["unknown_source"] * len(input)

        # 验证 docs_format 参数（只支持 "raw" 或 "pending_parse"）
        if docs_format not in (FULL_DOCS_FORMAT_RAW, FULL_DOCS_FORMAT_PENDING_PARSE):
            raise ValueError(
                f"Unsupported docs_format {docs_format!r}; expected "
                f"{FULL_DOCS_FORMAT_RAW!r} or {FULL_DOCS_FORMAT_PENDING_PARSE!r}. "
                "The 'lightrag' enqueue format was removed; already-parsed "
                "documents are resumed via the full_docs parse_format marker "
                "and ReuseParser."
            )
        if parse_engine is not None and len(parse_engine) != len(input):
            raise ValueError(
                "Number of parse engines must match the number of documents"
            )
        if process_options is not None and len(process_options) != len(input):
            raise ValueError(
                "Number of process options must match the number of documents"
            )
        if chunk_options is not None and len(chunk_options) != len(input):
            raise ValueError(
                "Number of chunk_options dicts must match the number of documents"
            )

        def _parse_engine_at(index: int) -> str | None:
            """获取指定索引文档的解析引擎名称

            【解析引擎提示语法】
            parse_engine 可以携带参数，如 "mineru(page_range=1-3,language=en)"
            本函数解码、验证并重新规范化编码。
            """
            if parse_engine is None:
                return None
            raw = str(parse_engine[index] or "").strip()
            if not raw:
                return None
            # 延迟导入（避免循环依赖）
            from lightrag.parser.routing import (
                decode_parse_engine,   # 解码引擎提示字符串
                encode_parse_engine,   # 重新编码为规范格式
            )

            # 解码引擎名称和参数，errs 包含验证错误列表
            engine, params, errs = decode_parse_engine(raw)
            if errs:
                raise ValueError(f"Invalid parse_engine {raw!r}: " + "; ".join(errs))
            if not engine:
                return None
            # 如果有参数，重新编码为规范格式；否则直接返回引擎名
            return encode_parse_engine(engine, params) if params else engine

        def _process_options_at(index: int) -> str:
            """获取指定索引文档的处理选项字符串（如 "F" 表示固定分块）"""
            if process_options is None:
                return ""
            from lightrag.parser.routing import sanitize_process_options

            return sanitize_process_options(process_options[index])

        def _chunk_options_at(index: int) -> dict[str, Any]:
            """获取指定索引文档的分块器参数快照

            【分块器参数快照的作用】
            在入队时冻结每个文档的分块参数，这样即使后续全局配置变更，
            已入队的文档仍使用入队时的参数进行处理。

            【处理逻辑】
            - 如果调用者提供了 chunk_options，则精简为当前策略的子字典
            - 否则从 self.addon_params['chunker'] 构建新快照

            返回:
                dict: 分块器参数字典（仅包含实际使用的参数）
            """
            from lightrag.parser.routing import (
                resolve_chunk_options,
                slim_chunk_options,
            )

            doc_options = _process_options_at(index)
            if chunk_options is not None:
                return slim_chunk_options(chunk_options[index], doc_options)
            return resolve_chunk_options(self.addon_params, process_options=doc_options)

        # ===== 步骤 1：验证 ID 并构建文档内容 =====
        # 当提供了 ids 时，表示 SDK 直接插入路径（ainsert），不做内容去重
        if ids is not None:
            if len(ids) != len(input):
                raise ValueError("Number of IDs must match the number of documents")
            if len(ids) != len(set(ids)):
                raise ValueError("IDs must be unique")

        # 【文件名规范化】去除提示语法，统一用于 UI 显示、文件名去重和 doc_id 生成
        file_paths_canonical = [
            normalize_document_file_path(path) for path in file_paths
        ]
        contents: dict[str, dict[str, Any]] = {}       # {文档ID: 内容数据}
        source_to_doc_id: dict[str, str] = {}           # {文件路径: 文档ID}（批次内文件名去重）
        content_hash_to_doc_id: dict[str, str] = {}     # {内容哈希: 文档ID}（批次内内容去重）
        duplicate_attempts: list[dict[str, Any]] = []   # 重复文档记录列表

        def _add_content(
            index: int,
            content: str,
            doc_format: str,
        ) -> None:
            """将单个文档添加到 contents 字典（包含去重检查）

            【doc_id 生成策略】
            1. 如果提供了 ids → 直接使用
            2. 如果有已知文件来源 → 用文件路径生成 MD5 哈希
            3. 如果是 raw 格式 → 用内容生成 MD5 哈希
            4. 其他情况 → 用文件路径+跟踪ID+索引生成

            【批次内去重】
            - 文件名去重：同一批次中不允许相同文件名
            - 内容哈希去重：同一批次中不允许相同内容
            """
            file_path_canonical = file_paths_canonical[index]

            body_length = len(content)

            # 计算内容哈希（用于去重）：pending_parse 格式跳过（内容稍后提取）
            content_hash: str | None = None
            if doc_format == FULL_DOCS_FORMAT_RAW:
                content_hash = compute_text_content_hash(content or "")

            # 检查是否有已知的文件来源（非 "unknown_source"）
            known_source = has_known_document_source(file_path_canonical)
            # 【doc_id 生成策略】按优先级选择生成方式
            if ids is not None:
                doc_id = ids[index]  # 策略 1：直接使用提供的 ID
            elif known_source:
                doc_id = compute_mdhash_id(file_path_canonical, prefix="doc-")  # 策略 2：用文件路径
            elif doc_format == FULL_DOCS_FORMAT_RAW:
                doc_id = compute_mdhash_id(content or "", prefix="doc-")  # 策略 3：用内容
            else:
                doc_id = compute_mdhash_id(
                    f"{file_path_canonical}-{track_id}-{index}", prefix="doc-"
                )  # 策略 4：组合生成

            # 【批次内文件名去重】同一批次中不允许相同文件名
            if known_source and file_path_canonical in source_to_doc_id:
                duplicate_attempts.append(
                    {
                        "doc_id": doc_id,
                        "original_doc_id": source_to_doc_id[file_path_canonical],
                        "file_path": file_path_canonical,
                        "content_length": body_length,
                        "existing_status": "batch_duplicate",
                        "existing_track_id": "",
                        "duplicate_kind": "filename",
                    }
                )
                return

            # 【批次内内容哈希去重】不同文件名但相同内容也视为重复
            if content_hash and content_hash in content_hash_to_doc_id:
                duplicate_attempts.append(
                    {
                        "doc_id": doc_id,
                        "original_doc_id": content_hash_to_doc_id[content_hash],
                        "file_path": file_path_canonical,
                        "content_length": body_length,
                        "existing_status": "batch_duplicate",
                        "existing_track_id": "",
                        "duplicate_kind": "content_hash",
                    }
                )
                return

            # 记录已见过的文件名和内容哈希（用于后续去重检查）
            if known_source:
                source_to_doc_id[file_path_canonical] = doc_id
            if content_hash:
                content_hash_to_doc_id[content_hash] = doc_id

            # 构建文档内容数据字典
            content_data: dict[str, Any] = {
                "content": content,              # 文档文本内容
                "file_path": file_path_canonical, # 规范化文件路径
                "parse_format": doc_format,       # 解析格式（raw/pending_parse）
            }
            if content_hash:
                content_data["content_hash"] = content_hash
            if engine := _parse_engine_at(index):
                content_data["parse_engine"] = engine
            if doc_format == FULL_DOCS_FORMAT_PENDING_PARSE:
                source_file = Path(str(file_paths[index] or "").strip()).name
                if has_known_document_source(source_file):
                    content_data["source_file"] = source_file
            options_str = _process_options_at(index)
            if options_str:
                content_data["process_options"] = options_str
            # 在入队时始终快照 chunk_options（冻结参数，不受后续配置变更影响）
            content_data["chunk_options"] = _chunk_options_at(index)
            contents[doc_id] = content_data  # 存入 contents 字典

        # 【文档格式分发】根据 ids 和 docs_format 决定处理方式
        # ids 优先级高于 docs_format：显式 ids 表示 SDK 直接插入路径
        if ids is not None:
            # SDK 直接插入：清理文本后以 RAW 格式入队
            for i, doc in enumerate(input):
                cleaned_content = sanitize_text_for_encoding(doc)  # 清理编码不安全的字符
                _add_content(
                    i,
                    cleaned_content,
                    FULL_DOCS_FORMAT_RAW,
                )
        elif docs_format == FULL_DOCS_FORMAT_PENDING_PARSE:
            # 服务器上传：延迟解析，内容可能为空
            for i, doc in enumerate(input):
                _add_content(
                    i,
                    doc or "",
                    FULL_DOCS_FORMAT_PENDING_PARSE,
                )
        else:
            for i, doc in enumerate(input):
                cleaned_content = sanitize_text_for_encoding(doc)
                _add_content(i, cleaned_content, FULL_DOCS_FORMAT_RAW)

        # ===== 步骤 2：生成文档初始状态（不包含内容） =====
        def _initial_doc_status(content_data: dict[str, Any]) -> dict[str, Any]:
            """构建文档的初始状态记录（写入 doc_status 存储）"""
            body_text = content_data.get("content", "")
            base: dict[str, Any] = {
                "status": DocStatus.PENDING,
                "content_summary": get_content_summary(body_text),
                "content_length": len(body_text),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "file_path": content_data["file_path"],
                "track_id": track_id,
            }
            if content_data.get("content_hash"):
                base["content_hash"] = content_data["content_hash"]
            metadata: dict[str, Any] = {}
            options_str = content_data.get("process_options") or ""
            # 将 process_options 镜像到 metadata（方便管理 UI 直接显示，无需查询 full_docs）
            if options_str:
                metadata["process_options"] = options_str
            source_file = _read_source_file(content_data)
            if source_file:
                metadata["source_file"] = source_file
            if metadata:
                base["metadata"] = metadata
            return base

        # 为所有文档生成初始状态记录
        new_docs: dict[str, Any] = {
            id_: _initial_doc_status(content_data)
            for id_, content_data in contents.items()
        }

        # 【入队序列化锁】防止并发入队导致去重失效
        # 场景：两个并发入队请求包含相同内容，如果都先读取 doc_status 再写入，
        # 两者都会通过去重检查，导致相同内容被写入两次。
        # 此锁确保“读取-去重-写入”是原子操作。
        # 锁顺序：enqueue_serialize → pipeline_status_lock
        enqueue_serialize_lock = get_namespace_lock(
            "enqueue_serialize", workspace=self.workspace
        )

        async with enqueue_serialize_lock:
            # ===== 步骤 3：过滤已处理的文档（全局去重） =====
            all_new_doc_ids = set(new_docs.keys())
            # 排除已存在于 doc_status 中的文档 ID（无论状态如何，同名即视为重复）
            # 恢复半处理文档是管道恢复逻辑的职责，不在入队路径处理
            unique_new_doc_ids = await self.doc_status.filter_keys(all_new_doc_ids)

            for doc_id in list(unique_new_doc_ids):
                content_data = contents[doc_id]

                # 3a. 文件名去重：相同文件名始终视为重复
                match = await get_existing_doc_by_file_basename(
                    self.doc_status, content_data["file_path"]
                )
                if match:
                    existing_doc_id, existing_doc = match
                    unique_new_doc_ids.discard(doc_id)
                    duplicate_attempts.append(
                        {
                            "doc_id": doc_id,
                            "original_doc_id": existing_doc_id,
                            "file_path": content_data["file_path"],
                            "content_length": new_docs.get(doc_id, {}).get(
                                "content_length", 0
                            ),
                            "existing_status": doc_status_field(
                                existing_doc, "status", "unknown"
                            ),
                            "existing_track_id": doc_status_field(
                                existing_doc, "track_id", ""
                            ),
                            "duplicate_kind": "filename",
                        }
                    )
                    continue

                # 3b. 内容哈希去重：不同文件名但相同内容也视为重复
                content_hash = content_data.get("content_hash")
                if not content_hash:
                    continue
                hash_match = await get_existing_doc_by_content_hash(
                    self.doc_status, content_hash
                )
                if hash_match:
                    existing_doc_id, existing_doc = hash_match
                    unique_new_doc_ids.discard(doc_id)
                    duplicate_attempts.append(
                        {
                            "doc_id": doc_id,
                            "original_doc_id": existing_doc_id,
                            "file_path": content_data["file_path"],
                            "content_length": new_docs.get(doc_id, {}).get(
                                "content_length", 0
                            ),
                            "existing_status": doc_status_field(
                                existing_doc, "status", "unknown"
                            ),
                            "existing_track_id": doc_status_field(
                                existing_doc, "track_id", ""
                            ),
                            "duplicate_kind": "content_hash",
                        }
                    )

            # 处理重复文档 - 创建可跟踪的记录（使用当前 track_id）
            ignored_ids = list(all_new_doc_ids - unique_new_doc_ids)
            for doc_id in ignored_ids:
                if any(
                    attempt.get("doc_id") == doc_id for attempt in duplicate_attempts
                ):
                    continue
                existing_doc = await self.doc_status.get_by_id(doc_id)
                duplicate_attempts.append(
                    {
                        "doc_id": doc_id,
                        "original_doc_id": doc_id,
                        "file_path": new_docs.get(doc_id, {}).get(
                            "file_path", "unknown_source"
                        ),
                        "content_length": new_docs.get(doc_id, {}).get(
                            "content_length", 0
                        ),
                        "existing_status": (
                            existing_doc.get("status", "unknown")
                            if existing_doc
                            else "unknown"
                        ),
                        "existing_track_id": (
                            existing_doc.get("track_id", "") if existing_doc else ""
                        ),
                        "duplicate_kind": "filename",
                    }
                )

            # 如果有重复文档，创建 FAILED 状态的记录（方便用户查看重复原因）
            if duplicate_attempts:
                duplicate_docs: dict[str, Any] = {}
                for index, attempt in enumerate(duplicate_attempts):
                    doc_id = attempt["doc_id"]
                    file_path = attempt.get("file_path") or "unknown_source"
                    duplicate_kind = attempt.get("duplicate_kind") or "filename"
                    logger.warning(
                        f"Duplicate document detected ({duplicate_kind}): "
                        f"{doc_id} ({file_path})"
                    )

                    # 为重复记录生成唯一 ID（前缀 "dup-"）
                    dup_record_id = compute_mdhash_id(
                        f"{doc_id}-{track_id}-{index}-{file_path}", prefix="dup-"
                    )
                    # 根据重复类型设置不同的错误消息
                    if duplicate_kind == "content_hash":
                        error_prefix = (
                            "Identical content already exists under another filename."
                        )
                    else:
                        error_prefix = "File name already exists."
                    duplicate_docs[dup_record_id] = {
                        "status": DocStatus.FAILED,
                        "content_summary": (
                            f"[DUPLICATE:{duplicate_kind}] Original document: "
                            f"{attempt.get('original_doc_id', doc_id)}"
                        ),
                        "content_length": attempt.get("content_length", 0),
                        "chunks_count": 0,
                        "chunks_list": [],
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                        "file_path": file_path,
                        "track_id": track_id,  # Use current track_id for tracking
                        "error_msg": (
                            f"{error_prefix} "
                            f"Original doc_id: {attempt.get('original_doc_id', doc_id)}, "
                            f"Status: {attempt.get('existing_status', 'unknown')}"
                        ),
                        "metadata": {
                            "is_duplicate": True,
                            "duplicate_kind": duplicate_kind,
                            "original_doc_id": attempt.get("original_doc_id", doc_id),
                            "original_track_id": attempt.get("existing_track_id", ""),
                        },
                    }

                # 将重复记录存储到 doc_status
                if duplicate_docs:
                    await self.doc_status.upsert(duplicate_docs)
                    logger.info(
                        f"Created {len(duplicate_docs)} duplicate document records with track_id: {track_id}"
                    )

            # 过滤 new_docs，只保留唯一 ID 的文档
            new_docs = {
                doc_id: new_docs[doc_id]
                for doc_id in unique_new_doc_ids
                if doc_id in new_docs
            }

            # 如果没有新文档，直接返回
            if not new_docs:
                logger.warning("No new unique documents were found.")
                return

            # ===== 步骤 4：存储文档内容和状态 =====
            # 先写入 full_docs（文档内容），再写入 doc_status（状态）
            # 【写入顺序很重要】full_docs 先于 doc_status，确保一致性检查不会看到幽灵行
            full_docs_data = {
                doc_id: {
                    "content": contents[doc_id].get("content", ""),  # 文档文本内容
                    "file_path": contents[doc_id]["file_path"],      # 文件路径
                    "parse_format": contents[doc_id].get(
                        "parse_format", FULL_DOCS_FORMAT_RAW
                    ),  # 解析格式
                }
                for doc_id in new_docs.keys()
            }
            # 添加可选字段（内容哈希、解析引擎、处理选项、分块参数）
            for doc_id in new_docs.keys():
                if contents[doc_id].get("content_hash"):
                    full_docs_data[doc_id]["content_hash"] = contents[doc_id][
                        "content_hash"
                    ]
                if contents[doc_id].get("parse_engine"):
                    full_docs_data[doc_id]["parse_engine"] = contents[doc_id][
                        "parse_engine"
                    ]
                if contents[doc_id].get("process_options"):
                    full_docs_data[doc_id]["process_options"] = contents[doc_id][
                        "process_options"
                    ]
                # chunk_options 在入队时始终被填充，无条件持久化
                if contents[doc_id].get("chunk_options") is not None:
                    full_docs_data[doc_id]["chunk_options"] = contents[doc_id][
                        "chunk_options"
                    ]
            # 写入 full_docs 存储
            await self.full_docs.upsert(full_docs_data)
            # 立即持久化到磁盘（防止崩溃丢失数据）
            await self.full_docs.index_done_callback()

            # 写入 doc_status 存储（不包含内容，只包含状态信息）
            await self.doc_status.upsert(new_docs)
            logger.debug(f"Stored {len(new_docs)} new unique documents")

        # 【通知处理循环】如果有正在运行的处理循环，设置 request_pending 标志
        # 处理循环在每个批次后检查此标志，发现为 True 时重新查询 doc_status
        # 获取新入队的 PENDING 文档。没有此通知，新文档可能被遗漏。
        async with pipeline_status_lock:
            if pipeline_status.get("busy"):
                pipeline_status["request_pending"] = True

        return track_id  # 返回跟踪 ID（用于监控处理状态）

    async def apipeline_enqueue_error_documents(
        self,
        error_files: list[dict[str, Any]],
        track_id: str | None = None,
    ) -> None:
        """记录文件提取错误到 doc_status 存储

        【作用】
        当文件在提取过程中失败时，创建错误文档记录，
        包含失败信息以便调试和监控。

        参数:
            error_files: 错误信息字典列表，每个字典包含：
                - file_path: 原始文件名/路径
                - error_description: 简短错误描述
                - original_error: 完整错误消息
                - file_size: 文件大小（字节）
            track_id: 跟踪 ID（用于分组相关操作）
        """
        # 如果没有错误文件，直接返回
        if not error_files:
            logger.debug("No error files to record")
            return

        # 如果未提供跟踪 ID，自动生成一个
        if track_id is None or track_id.strip() == "":
            track_id = generate_track_id("error")

        error_docs: dict[str, Any] = {}  # 错误文档记录字典
        current_time = datetime.now(timezone.utc).isoformat()  # 当前 UTC 时间

        # 遍历每个错误文件，创建错误记录
        for error_file in error_files:
            file_path = normalize_document_file_path(
                error_file.get("file_path", "unknown_file")
            )
            error_description = error_file.get(
                "error_description", "File extraction failed"
            )
            original_error = error_file.get("original_error", "Unknown error")
            file_size = error_file.get("file_size", 0)

            # 生成唯一的 doc_id（前缀 "error-"）
            doc_id_content = f"{file_path}-{error_description}"
            doc_id = compute_mdhash_id(doc_id_content, prefix="error-")

            # 构建错误文档记录（状态为 FAILED）
            error_docs[doc_id] = {
                "status": DocStatus.FAILED,       # 失败状态
                "content_summary": error_description,  # 错误描述
                "content_length": file_size,      # 文件大小
                "error_msg": original_error,      # 完整错误消息
                "chunks_count": 0,                # 失败文件没有文本块
                "chunks_list": [],
                "created_at": current_time,
                "updated_at": current_time,
                "file_path": file_path,
                "track_id": track_id,
                "metadata": {
                    "error_type": "file_extraction_error",  # 错误类型标记
                },
            }

        # 将错误文档存储到 doc_status
        if error_docs:
            await self.doc_status.upsert(error_docs)
            # Log each error for debugging
            for doc_id, error_doc in error_docs.items():
                logger.error(
                    f"File processing error: - ID: {doc_id} {error_doc['file_path']}"
                )

    async def apipeline_process_enqueue_documents(self) -> None:
        """文档处理主管道 - 处理待处理文档

        【这是文档处理的核心方法】
        工作流程：
        1. 获取所有待处理、失败和异常终止的文档
        2. 验证文档数据一致性并修复问题
        3. 将文档内容分割为文本块
        4. 对每个文本块进行实体和关系提取
        5. 更新文档状态

        【并发控制】
        - 使用 pipeline_status["busy"] 确保同一时间只有一个处理循环
        - 如果已有处理循环在运行，设置 request_pending 标志并返回
        - 处理循环在每个批次后检查 request_pending，决定是否继续

        【取消机制】
        - 用户可通过设置 cancellation_requested=True 取消处理
        - 内部错误可设置 cancellation_reason="internal_error" 强制停止
        """
        # 获取管道状态和锁（用于并发控制）
        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=self.workspace
        )
        pipeline_status_lock = get_namespace_lock(
            "pipeline_status", workspace=self.workspace
        )

        # 【获取处理权】在锁保护下检查是否已有处理循环在运行
        async with pipeline_status_lock:
            if not pipeline_status.get("busy", False):
                # 没有处理循环在运行，获取待处理文档
                to_process_docs: dict[
                    str, DocProcessingStatus
                ] = await self.doc_status.get_docs_by_statuses(
                    list(_INFLIGHT_DOC_STATUSES)  # PENDING/PROCESSING/FAILED/PARSING/ANALYZING
                )

                # 如果没有待处理文档，直接返回
                if not to_process_docs:
                    logger.info("No documents to process")
                    return

                # 初始化管道状态
                pipeline_status.update(
                    {
                        "busy": True,           # 标记为忙碌（阻止其他处理循环）
                        "job_name": "Default Job",  # 作业名称
                        "job_start": datetime.now(timezone.utc).isoformat(),  # 开始时间
                        "docs": 0,              # 文档总数
                        "batchs": 0,            # 批次总数
                        "cur_batch": 0,         # 当前批次编号
                        "request_pending": False,  # 清除之前的请求标志
                        "cancellation_requested": False,  # 初始化取消标志
                        "cancellation_reason": None,  # 取消原因
                        "cancellation_detail": None,  # 取消详情
                        "latest_message": "",   # 最新消息
                    }
                )
                # 清空历史消息列表（保持共享列表对象不变）
                del pipeline_status["history_messages"][:]
            else:
                # 已有处理循环在运行，设置请求标志并返回
                pipeline_status["request_pending"] = True
                logger.info(
                    "Another process is already processing the document queue. Request queued."
                )
                return

        # 【原子退出标志】跟踪循环是否已在同一临界区内释放了 busy
        # 这确保退出交接是原子的：并发入队可以在释放 busy 之前设置
        # request_pending（循环继续），或在之后设置（看到 busy=False，
        # 通过自己的 process_enqueue 调用启动新循环）。
        busy_released_in_loop = False

        try:
            # 【主处理循环】持续处理文档直到没有更多文档或请求
            while True:
                # 在主循环开始时检查取消请求
                async with pipeline_status_lock:
                    if pipeline_status.get("cancellation_requested", False):
                        # 在重置原因之前读取取消原因
                        is_internal = (
                            pipeline_status.get("cancellation_reason")
                            == "internal_error"
                        )
                        label = self._cancellation_label(pipeline_status)
                        pipeline_status["request_pending"] = False
                        pipeline_status["cancellation_requested"] = False

                        if is_internal:
                            # 不可恢复的存储错误：停止是有意的
                            # 受影响的文档保持排队状态，存储问题解决后重新处理
                            log_message = self._internal_halt_message(label)
                            logger.error(log_message)
                        else:
                            # 用户取消
                            log_message = f"Pipeline cancelled ({label})"
                            logger.info(log_message)
                        pipeline_status["latest_message"] = log_message
                        pipeline_status["history_messages"].append(log_message)
                        pipeline_status["cancellation_reason"] = None
                        pipeline_status["cancellation_detail"] = None

                        # 直接退出，跳过 request_pending 检查
                        return

                # 如果没有待处理文档，尝试释放 busy 或获取新文档
                if not to_process_docs:
                    log_message = "All enqueued documents have been processed"
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    pipeline_status["history_messages"].append(log_message)
                    if await self._atomic_release_busy_or_consume_pending(
                        pipeline_status, pipeline_status_lock
                    ):
                        busy_released_in_loop = True
                        break
                    to_process_docs = await self.doc_status.get_docs_by_statuses(
                        list(_INFLIGHT_DOC_STATUSES)
                    )
                    continue

                # 验证文档数据一致性并修复问题
                to_process_docs = await self._validate_and_fix_document_consistency(
                    to_process_docs, pipeline_status, pipeline_status_lock
                )

                if not to_process_docs:
                    log_message = (
                        "No valid documents to process after consistency check"
                    )
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    pipeline_status["history_messages"].append(log_message)
                    if await self._atomic_release_busy_or_consume_pending(
                        pipeline_status, pipeline_status_lock
                    ):
                        busy_released_in_loop = True
                        break
                    to_process_docs = await self.doc_status.get_docs_by_statuses(
                        list(_INFLIGHT_DOC_STATUSES)
                    )
                    continue

                # 更新管道状态（文档数量、批次信息）
                log_message = f"Processing {len(to_process_docs)} document(s)"
                logger.info(log_message)
                pipeline_status["docs"] = len(to_process_docs)
                pipeline_status["batchs"] = len(to_process_docs)
                pipeline_status["cur_batch"] = 0
                pipeline_status["latest_message"] = log_message
                pipeline_status["history_messages"].append(log_message)

                # 【执行批次处理】解析 → 分析 → 提取
                await self._run_pipeline_batch(
                    to_process_docs,
                    pipeline_status=pipeline_status,
                    pipeline_status_lock=pipeline_status_lock,
                )

                # 【原子退出交接】如果批次期间设置了 request_pending，
                # 清除并重新获取；否则在同一锁下释放 busy
                if await self._atomic_release_busy_or_consume_pending(
                    pipeline_status, pipeline_status_lock
                ):
                    busy_released_in_loop = True
                    break

                # 有待处理请求，继续处理新文档
                log_message = "Processing additional documents due to pending request"
                logger.info(log_message)
                pipeline_status["latest_message"] = log_message
                pipeline_status["history_messages"].append(log_message)

                # 重新获取待处理文档
                to_process_docs = await self.doc_status.get_docs_by_statuses(
                    list(_INFLIGHT_DOC_STATUSES)
                )

        finally:
            # 【清理阶段】无论正常退出还是异常，都会执行
            stopped_message = "Enqueued document processing pipeline stopped"
            logger.info(stopped_message)
            # 如果循环已在原子退出检查中释放了 busy，不要在这里覆盖它
            # 并发入队可能已观察到 busy=False 并启动了新的处理
            async with pipeline_status_lock:
                if not busy_released_in_loop:
                    pipeline_status["busy"] = False  # 释放忙碌标志
                # 检查是否有内部错误停止（在清除原因之前读取）
                internal_halt = None
                if pipeline_status.get("cancellation_reason") == "internal_error":
                    internal_halt = self._internal_halt_message(
                        self._cancellation_label(pipeline_status)
                    )
                    logger.error(internal_halt)
                # 重置取消标志
                pipeline_status["cancellation_requested"] = False
                pipeline_status["cancellation_reason"] = None
                pipeline_status["cancellation_detail"] = None
                pipeline_status["history_messages"].append(stopped_message)
                if internal_halt is not None:
                    pipeline_status["history_messages"].append(internal_halt)
                    pipeline_status["latest_message"] = internal_halt
                else:
                    pipeline_status["latest_message"] = stopped_message

    # ============================================================
    # 管道编排（批次处理和工作器管理）
    # ============================================================

    async def _run_pipeline_batch(
        self,
        to_process_docs: dict[str, DocProcessingStatus],
        *,
        pipeline_status: dict,
        pipeline_status_lock,
    ) -> None:
        """运行一批待处理文档通过解析 → 分析 → 处理队列

        【三层级联队列架构】
        - 第 1 层：内容解析（parse_native / parse_mineru / parse_docling）
        - 第 2 层：多模态分析（analyze_multimodal）
        - 第 3 层：实体/关系提取（process_single_document）

        【工作流程】
        1. 创建解析队列（每个解析引擎一个）
        2. 启动工作器任务（解析/分析/处理）
        3. 将文档放入对应的解析队列
        4. 等待所有队列处理完成
        5. 取消工作器并清理
        """
        total_files = len(to_process_docs)  # 总文件数
        # 设置作业名称（用于 UI 显示）
        pipeline_status["job_name"] = self._format_job_name(
            to_process_docs, total_files
        )

        # 锁定解析器注册表快照（整个批次内不变）
        # 为每个不同的 queue_group 创建一个解析队列（至少包含 "native"）
        parser_specs = parser_specs_snapshot()
        queue_groups = {spec.queue_group for spec in parser_specs.values()}
        parse_queues = {
            group: asyncio.Queue(maxsize=self.queue_size_parse)
            for group in queue_groups
        }

        # 创建批次运行上下文（打包所有共享状态）
        ctx = _BatchRunContext(
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
            semaphore=asyncio.Semaphore(self.max_parallel_insert),  # 并发控制信号量
            total_files=total_files,
            parse_queues=parse_queues,
            parser_specs=parser_specs,
            q_analyze=asyncio.Queue(maxsize=self.queue_size_analyze),  # 分析队列
            q_process=asyncio.Queue(maxsize=self.queue_size_insert),   # 处理队列
        )

        def _group_concurrency(group: str) -> int:
            """获取指定队列组的并发工作器数量

            【内置组】使用 LightRAG 实例字段（如 max_parallel_parse_native）
            【第三方组】使用注册时指定的 concurrency 值
            【无主组】共享 native 的并发数
            """
            field_name = f"max_parallel_parse_{group}"
            if hasattr(self, field_name):
                # 内置组：检查是否有插件错误地声明了 concurrency
                ignored = [
                    s.engine_name
                    for s in parser_specs.values()
                    if s.queue_group == group and s.concurrency is not None
                ]
                if ignored:
                    logger.warning(
                        "[parse] queue_group %r is built-in (sized by %s=%d); "
                        "spec-level concurrency from %s is ignored",
                        group,
                        field_name,
                        getattr(self, field_name),
                        ignored,
                    )
                return getattr(self, field_name)
            # 第三方组：查找声明了 concurrency 的所有者
            owners = [
                s
                for s in parser_specs.values()
                if s.queue_group == group and s.concurrency is not None
            ]
            if len(owners) > 1:
                raise ValueError(
                    f"queue_group {group!r} has multiple concurrency owners: "
                    f"{[s.engine_name for s in owners]}"
                )
            if owners:
                return owners[0].concurrency
            return self.max_parallel_parse_native  # 默认使用 native 的并发数

        # 【重要】在启动任何任务之前解析所有组的工作器数量
        # _group_concurrency 可能抛出异常（多个 concurrency 所有者）
        # 在这里抛出可以避免孤立已启动的工作器
        group_worker_counts = {
            group: max(1, _group_concurrency(group)) for group in parse_queues
        }

        # ===== 启动工作器任务 =====
        workers: list[asyncio.Task] = []
        # 第 1 层：解析工作器（每个队列组多个）
        for group, queue in parse_queues.items():
            for _ in range(group_worker_counts[group]):
                workers.append(
                    asyncio.create_task(self._parse_worker(group, queue, ctx))
                )
        # 第 2 层：分析工作器（多模态分析）
        for _ in range(max(1, self.max_parallel_analyze)):
            workers.append(asyncio.create_task(self._analyze_worker(ctx)))
        # 第 3 层：处理工作器（实体/关系提取）
        for _ in range(max(1, self.max_parallel_insert)):
            workers.append(asyncio.create_task(self._process_worker(ctx)))

        # 【工作器取消保证】即使入队或队列 join 抛出异常，也必须取消工作器
        # 否则工作器会继续运行，而调用者的 finally 已清除了 busy
        try:
            # 将待处理文件放入正确的解析队列
            for current_file_number, (doc_id, status_doc) in enumerate(
                to_process_docs.items(), start=1
            ):
                file_path = getattr(status_doc, "file_path", "unknown_source")
                # 【单文档隔离】单个文档的失败不应影响整个批次
                try:
                    content_data = await self.full_docs.get_by_id(doc_id) or {}
                except Exception as e:
                    # 单个文档读取失败：标记该文档为 FAILED，继续处理其他文档
                    await self._finalize_doc_failure(
                        doc_id=doc_id,
                        status_doc=status_doc,
                        file_path=file_path,
                        error=e,
                        stage_label="parse",
                        current_file_number=current_file_number,
                        total_files=total_files,
                        failed_chunks_snapshot=([], 0),
                        pending_tasks=[],
                        metadata_extra={},
                        pipeline_status=pipeline_status,
                        pipeline_status_lock=pipeline_status_lock,
                    )
                    continue
                # 根据引擎的 queue_group 选择并发池
                # 工作器会重新解析实际的解析器；这里只决定文档进入哪个队列
                key = resolve_stored_document_parser_engine(
                    file_path=file_path,
                    content_data=content_data,
                )
                spec = parser_specs.get(key)
                group = spec.queue_group if spec is not None else "native"
                queue = ctx.parse_queues.get(group, ctx.parse_queues["native"])
                await queue.put((doc_id, status_doc))  # 放入解析队列

            # 等待所有队列处理完成
            await asyncio.gather(*(q.join() for q in ctx.parse_queues.values()))  # 解析队列
            await ctx.q_analyze.join()  # 分析队列
            await ctx.q_process.join()  # 处理队列
        finally:
            # 取消所有工作器并等待完成
            for w in workers:
                w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

        # 如果批次因内部存储错误中止，共享刷新缓冲区可能仍持有已标记为 FAILED 的文档记录
        # 丢弃它们，避免重新刷新或携带到下一个批次
        async with pipeline_status_lock:
            internal_abort = (
                pipeline_status.get("cancellation_requested", False)
                and pipeline_status.get("cancellation_reason") == "internal_error"
            )
        if internal_abort:
            await self._discard_pending_index_ops()

    async def _validate_and_fix_document_consistency(
        self,
        to_process_docs: dict[str, DocProcessingStatus],
        pipeline_status: dict,
        pipeline_status_lock: asyncio.Lock,
    ) -> dict[str, DocProcessingStatus]:
        """验证并修复文档数据一致性

        【作用】
        检查每个文档在 full_docs 中是否有对应的内容：
        - 如果内容不存在且文档状态为 FAILED → 保留（供人工审查）
        - 如果内容不存在且文档状态非 FAILED → 删除不一致的条目
        - 将中断的文档（PROCESSING/PARSING/ANALYZING/FAILED）重置为 PENDING

        参数:
            to_process_docs: 待处理文档字典
            pipeline_status: 管道状态字典
            pipeline_status_lock: 管道状态锁

        返回:
            dict: 清理后的待处理文档字典
        """
        inconsistent_docs = []       # 不一致的文档列表（将被删除）
        failed_docs_to_preserve = [] # 需要保留的失败文档
        successful_deletions = 0     # 成功删除计数

        # 检查每个文档的数据一致性
        for doc_id, status_doc in to_process_docs.items():
            # 检查 full_docs 中是否存在对应内容
            content_data = await self.full_docs.get_by_id(doc_id)
            if not content_data:
                # 内容不存在：检查是否为需要保留的失败文档
                if (
                    hasattr(status_doc, "status")
                    and status_doc.status == DocStatus.FAILED
                ):
                    failed_docs_to_preserve.append(doc_id)  # 保留失败文档
                else:
                    inconsistent_docs.append(doc_id)  # 标记为不一致

        # 记录需要保留的失败文档
        if failed_docs_to_preserve:
            async with pipeline_status_lock:
                preserve_message = f"Preserving {len(failed_docs_to_preserve)} failed document entries for manual review"
                logger.info(preserve_message)
                pipeline_status["latest_message"] = preserve_message
                pipeline_status["history_messages"].append(preserve_message)

            # 从处理列表中移除失败文档（但保留在 doc_status 中）
            for doc_id in failed_docs_to_preserve:
                to_process_docs.pop(doc_id, None)

        # 删除不一致的文档条目（不包括失败文档）
        if inconsistent_docs:
            async with pipeline_status_lock:
                summary_message = (
                    f"Inconsistent document entries found: {len(inconsistent_docs)}"
                )
                logger.info(summary_message)
                pipeline_status["latest_message"] = summary_message
                pipeline_status["history_messages"].append(summary_message)

            successful_deletions = 0
            for doc_id in inconsistent_docs:
                try:
                    status_doc = to_process_docs[doc_id]
                    file_path = resolve_doc_file_path(status_doc=status_doc)

                    # 删除 doc_status 条目
                    await self.doc_status.delete([doc_id])
                    successful_deletions += 1

                    # 记录成功删除
                    async with pipeline_status_lock:
                        log_message = (
                            f"Deleted inconsistent entry: {doc_id} ({file_path})"
                        )
                        logger.info(log_message)
                        pipeline_status["latest_message"] = log_message
                        pipeline_status["history_messages"].append(log_message)

                    # 从处理列表中移除
                    to_process_docs.pop(doc_id, None)

                except Exception as e:
                    # 记录删除失败
                    async with pipeline_status_lock:
                        error_message = f"Failed to delete entry: {doc_id} - {str(e)}"
                        logger.error(error_message)
                        pipeline_status["latest_message"] = error_message
                        pipeline_status["history_messages"].append(error_message)

        # Final summary log
        # async with pipeline_status_lock:
        #     final_message = f"Successfully deleted {successful_deletions} inconsistent entries, preserved {len(failed_docs_to_preserve)} failed documents"
        #     logger.info(final_message)
        #     pipeline_status["latest_message"] = final_message
        #     pipeline_status["history_messages"].append(final_message)

        # 【文档状态重置】将所有待处理文档带入干净的 PENDING 状态
        # 处理两种情况：
        # 1. 中断的文档（PROCESSING/PARSING/ANALYZING/FAILED）→ 重置为 PENDING
        # 2. 已是 PENDING 但携带过时尝试字段的文档 → 规范化元数据
        docs_to_reset = {}    # 需要重置的文档
        reset_count = 0       # 重置计数
        normalized_count = 0  # 规范化计数

        for doc_id, status_doc in to_process_docs.items():
            # 检查文档在 full_docs 中是否有对应内容（一致性检查）
            content_data = await self.full_docs.get_by_id(doc_id)
            if not content_data:  # 一致性检查失败；已在上面处理
                continue
            status = getattr(status_doc, "status", None)
            # 检查是否为中断状态
            is_interrupted = status in (
                DocStatus.PROCESSING,
                DocStatus.FAILED,
                DocStatus.PARSING,
                DocStatus.ANALYZING,
            )
            # 只有当 PENDING 文档确实携带过时的尝试字段时才规范化
            needs_pending_normalize = (
                status == DocStatus.PENDING
                and doc_status_metadata_has_attempt_fields(status_doc)
            )
            if not (is_interrupted or needs_pending_normalize):
                continue

            # 保留已有的文本块信息
            preserved_chunks_list, preserved_chunks_count = (
                chunk_fields_from_status_doc(status_doc)
            )
            resolved_file_path = resolve_doc_file_path(
                status_doc=status_doc,
                content_data=content_data,
            )
            # 重置元数据：删除每次尝试的计时/结果字段，保留指令字段
            reset_metadata = doc_status_reset_metadata(status_doc)
            # 构建重置后的文档状态
            docs_to_reset[doc_id] = {
                "status": DocStatus.PENDING,  # 重置为 PENDING
                "content_summary": status_doc.content_summary,
                "content_length": status_doc.content_length,
                "chunks_count": preserved_chunks_count,
                "chunks_list": preserved_chunks_list,
                "created_at": status_doc.created_at,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "file_path": resolved_file_path,
                "track_id": getattr(status_doc, "track_id", ""),
                "content_hash": getattr(status_doc, "content_hash", None),
                "error_msg": "",  # 清空错误消息
                "metadata": reset_metadata,
            }

            # 同步到内存中的 status_doc（工作器会携带它继续处理）
            status_doc.status = DocStatus.PENDING
            status_doc.file_path = resolved_file_path
            status_doc.metadata = reset_metadata
            if is_interrupted:
                reset_count += 1
            else:
                normalized_count += 1

        # 如果有文档需要重置，更新 doc_status 存储
        if docs_to_reset:
            await self.doc_status.upsert(docs_to_reset)

            async with pipeline_status_lock:
                reset_message = (
                    f"Reset {reset_count} documents from "
                    "PARSING/ANALYZING/PROCESSING/FAILED to PENDING status"
                    + (
                        f"; normalized {normalized_count} PENDING document(s) "
                        "with stale metadata"
                        if normalized_count
                        else ""
                    )
                )
                logger.info(reset_message)
                pipeline_status["latest_message"] = reset_message
                pipeline_status["history_messages"].append(reset_message)

        return to_process_docs

    async def _atomic_release_busy_or_consume_pending(
        self,
        pipeline_status: dict,
        pipeline_status_lock,
    ) -> bool:
        """原子地决定是释放 busy 还是消费待处理请求

        【解决循环退出交接竞争】
        并发入队在处理循环即将退出时设置 request_pending，
        本方法在同一临界区内观察并处理，避免新文档被遗漏。

        返回:
            True: busy 已在同一锁下清除 → 调用者应退出循环
            False: request_pending 已设置 → 调用者应重新获取文档并继续
        """
        async with pipeline_status_lock:
            if pipeline_status.get("request_pending", False):
                # 有待处理请求：清除标志，返回 False（继续处理）
                pipeline_status["request_pending"] = False
                return False
            # 无待处理请求：释放 busy，返回 True（退出循环）
            pipeline_status["busy"] = False
            return True

    @staticmethod
    def _format_job_name(
        to_process_docs: dict[str, DocProcessingStatus],
        total_files: int,
    ) -> str:
        """构建管道状态中显示的作业名称

        格式："<第一个文件路径前20字符>[N files]"
        例如："document.pdf[5 files]"
        """
        first_doc = next(iter(to_process_docs.values()))
        first_doc_path = first_doc.file_path
        if first_doc_path:
            path_prefix = first_doc_path[:20] + (
                "..." if len(first_doc_path) > 20 else ""
            )
        else:
            path_prefix = "unknown_source"
        return f"{path_prefix}[{total_files} files]"

    # ============================================================
    # 级联队列工作器（第 1 层 → 第 2 层 → 第 3 层）
    # ============================================================

    async def _parse_worker(
        self,
        engine: str,
        in_q: asyncio.Queue,
        ctx: _BatchRunContext,
    ) -> None:
        """第 1 层工作器：解析文档内容

        【工作流程】
        1. 从队列获取 (doc_id, status_doc)
        2. 标记为 PARSING 状态
        3. 运行引擎特定的解析器（mineru / docling / native）
        4. 如果解析器修补了内容，刷新 content_hash
        5. 检查重复（_mark_duplicate_after_parse）或交给 q_analyze
        6. 异常时写入 FAILED 状态

        参数:
            engine: 解析引擎名称（队列组标识）
            in_q: 输入队列（解析队列）
            ctx: 批次运行上下文
        """
        while True:
            item = await in_q.get()  # 从队列获取任务（阻塞直到有任务）
            # 解析引擎归属（用于 FAILED 元数据）
            resolved_engine_w: str | None = None
            # doc_status 的 parse_engine 值（成功和失败时使用相同的值）
            status_engine_w: str | None = None
            try:
                doc_id_w, status_doc_w = item  # 解包文档 ID 和状态文档
                file_path_w = getattr(status_doc_w, "file_path", "unknown_source")
                # 【边界取消检查】如果用户取消了，跳过解析并标记为 FAILED
                if await self._cancellation_requested(
                    ctx.pipeline_status, ctx.pipeline_status_lock
                ):
                    await self._mark_doc_cancelled_in_stage(
                        doc_id=doc_id_w,
                        status_doc=status_doc_w,
                        file_path=file_path_w,
                        stage_label="parse",
                        pipeline_status=ctx.pipeline_status,
                        pipeline_status_lock=ctx.pipeline_status_lock,
                    )
                    continue
                # 从 full_docs 获取文档内容
                content_data_w = await self.full_docs.get_by_id(doc_id_w)
                if not content_data_w:
                    raise Exception(
                        f"Document content not found in full_docs for doc_id: {doc_id_w}"
                    )
                # 规范化 source_file 字段（兼容旧版 source_file_name）
                if isinstance(status_doc_w.metadata, dict):
                    source_file_w = _read_source_file(status_doc_w.metadata)
                    if source_file_w:
                        status_doc_w.metadata["source_file"] = source_file_w
                        if not _read_source_file(content_data_w):
                            content_data_w["source_file"] = source_file_w
                # 记录解析开始时间（用于阶段时长分析）
                if not isinstance(status_doc_w.metadata, dict):
                    status_doc_w.metadata = {}
                status_doc_w.metadata["parse_start_time"] = int(time.time())
                # 更新文档状态为 PARSING
                await self._upsert_doc_status_transition(
                    doc_id=doc_id_w,
                    status=DocStatus.PARSING,
                    status_doc=status_doc_w,
                    file_path=file_path_w,
                )
                # 记录日志
                async with ctx.pipeline_status_lock:
                    log_message = f"Parsing ({engine}): {doc_id_w}"
                    logger.info(log_message)
                    ctx.pipeline_status["latest_message"] = log_message
                    ctx.pipeline_status["history_messages"].append(log_message)
                # 从批次快照解析实际的解析器（快照一致性）
                specs = ctx.parser_specs
                doc_format_w = content_data_w.get("parse_format", FULL_DOCS_FORMAT_RAW)
                key = resolve_stored_document_parser_engine(
                    file_path=file_path_w, content_data=content_data_w
                )
                # PENDING_PARSE must resolve to a real (user-selectable) engine;
                # an internal key (reuse/passthrough) wrongly stored as
                # parse_engine is corrupt -> fail just this doc.
                if doc_format_w == FULL_DOCS_FORMAT_PENDING_PARSE:
                    key_spec = specs.get(key)
                    if key_spec is not None and not key_spec.user_selectable:
                        raise ValueError(
                            f"internal parser {key!r} is not a valid "
                            f"PENDING_PARSE engine: doc_id={doc_id_w}"
                        )
                parser = get_parser(key, specs=specs)
                if parser is None:
                    logger.warning(
                        "[parse] engine %r not registered; falling back to legacy",
                        key,
                    )
                effective_key = key if parser is not None else "legacy"
                resolved_engine_w = effective_key
                # When the stored parse_engine carries engine params AND the
                # engine that actually ran matches it, preserve the encoded
                # directive for the doc_status stamp so the per-file params stay
                # user-visible. Left None otherwise (no params, or an engine
                # mismatch / internal passthrough-reuse key) so the existing
                # resolver logic decides the displayed engine unchanged.
                _stored_pe_w = (
                    content_data_w.get("parse_engine")
                    if isinstance(content_data_w, dict)
                    else None
                )
                if _stored_pe_w and "(" in str(_stored_pe_w):
                    from lightrag.parser.routing import (
                        decode_parse_engine,
                        encode_parse_engine,
                        normalize_parser_engine,
                    )

                    if normalize_parser_engine(_stored_pe_w) == effective_key:
                        _, _stored_params_w, _ = decode_parse_engine(_stored_pe_w)
                        if _stored_params_w:
                            status_engine_w = encode_parse_engine(
                                effective_key, _stored_params_w
                            )
                parser = parser or get_parser("legacy", specs=specs)
                # Suffix gate only for real engines on a PENDING_PARSE parse;
                # reuse/passthrough (raw/lightrag/unknown_source) are skipped.
                if (
                    doc_format_w == FULL_DOCS_FORMAT_PENDING_PARSE
                    and effective_key in supported_parser_engines(specs)
                ):
                    suffix_w = parser_suffix(file_path_w)
                    if suffix_w not in suffix_capabilities(effective_key, specs):
                        raise ValueError(
                            f"engine {effective_key!r} does not support "
                            f".{suffix_w or '<no suffix>'}: doc_id={doc_id_w}"
                        )
                parsed_data_w = (
                    await parser.parse(
                        ParseContext(self, doc_id_w, file_path_w, content_data_w)
                    )
                ).to_dict()

                # Align the in-memory body with the sanitized copy that
                # _persist_parsed_full_docs wrote to full_docs: a parser may
                # return ParseResult(content=...) carrying the pre-clean text
                # (e.g. legacy returns the raw extraction verbatim). Downstream
                # this body feeds content_summary / content_length on doc_status
                # and the duplicate-check length, so leaving C0 control chars
                # (incl. NUL, which breaks PostgreSQL text writes) here would let
                # them reach doc_status. No-op for sidecar engines (already
                # cleaned at write_sidecar) and for already-clean content.
                if isinstance(parsed_data_w.get("content"), str):
                    parsed_data_w["content"] = strip_control_characters(
                        parsed_data_w["content"]
                    )

                # Mirror non-fatal parser warnings (e.g. legacy docx tables
                # missing w14:paraId) onto the in-memory status_doc so the
                # ANALYZING / PROCESSING / PROCESSED / FAILED upserts carry
                # the field through ``doc_status_transition_metadata``.
                parse_warnings_payload_w = parsed_data_w.get("parse_warnings")
                if parse_warnings_payload_w:
                    if not isinstance(status_doc_w.metadata, dict):
                        status_doc_w.metadata = {}
                    status_doc_w.metadata["parse_warnings"] = parse_warnings_payload_w

                # Mirror raw-bundle cache-hit flag from mineru/docling; cache-
                # miss runs (including parse_native, which has no cache
                # concept) stamp ``parse_end_time`` instead so post-mortem
                # can derive the parse-stage duration. The two fields are
                # mutually exclusive per attempt. Both are persisted right
                # below (before the doc enters q_analyze) so doc_status
                # reflects the parse end immediately; carry-over keeps them
                # visible across every later transition.
                if not isinstance(status_doc_w.metadata, dict):
                    status_doc_w.metadata = {}
                if parsed_data_w.get("parse_stage_skipped"):
                    status_doc_w.metadata["parse_stage_skipped"] = True
                else:
                    status_doc_w.metadata["parse_end_time"] = int(time.time())

                # Stamp the parse-stage extraction metadata (parse_format /
                # parse_engine) now that the engine has run and reported its
                # actual format/engine. These are determined here, so record
                # them at the PARSING upsert below instead of deferring to
                # PROCESSING; carry-over (_DOC_STATUS_METADATA_CARRY_OVER_KEYS)
                # then preserves them across ANALYZING → PROCESSING → PROCESSED.
                # ``resolve_doc_status_parse_engine`` is the shared resolver
                # used by process_single_document too, so the value never jumps
                # between the early and final writes. The engine source order
                # mirrors the process stage's read from full_docs: the parser's
                # own report wins, then the enqueue-time directive on
                # content_data (raw passthrough), then the format-based default.
                parse_format_w = (
                    parsed_data_w.get("parse_format") or FULL_DOCS_FORMAT_RAW
                )
                # ``status_engine_w`` (computed pre-parse) is the encoded
                # directive for the engine that actually ran; prefer it so the
                # recorded value keeps the per-file params, then the parser's
                # own bare report, then the stored value.
                explicit_engine_w = (
                    status_engine_w
                    or parsed_data_w.get("parse_engine")
                    or (
                        content_data_w.get("parse_engine")
                        if isinstance(content_data_w, dict)
                        else None
                    )
                )
                status_doc_w.metadata["parse_format"] = parse_format_w
                status_doc_w.metadata["parse_engine"] = resolve_doc_status_parse_engine(
                    parse_format_w, explicit_engine_w
                )

                # parse_* may have patched content_hash for
                # pending_parse → raw transitions.
                refreshed = await self.doc_status.get_by_id(doc_id_w)
                if refreshed:
                    refreshed_hash = (
                        refreshed.get("content_hash")
                        if isinstance(refreshed, dict)
                        else getattr(refreshed, "content_hash", None)
                    )
                    if refreshed_hash:
                        status_doc_w.content_hash = refreshed_hash

                if await self._mark_duplicate_after_parse(
                    doc_id=doc_id_w,
                    status_doc=status_doc_w,
                    file_path=file_path_w,
                    content_hash=status_doc_w.content_hash,
                    content_length=len(parsed_data_w.get("content", "")),
                    content_data=content_data_w,
                    pipeline_status=ctx.pipeline_status,
                    pipeline_status_lock=ctx.pipeline_status_lock,
                ):
                    continue

                # Compute content-derived fields here while the parse worker
                # still holds the body, and stamp them on status_doc so they
                # are persisted at the PARSING transition below. Downstream
                # stages (analyze / process) re-read the body from full_docs by
                # doc_id instead of carrying it through q_analyze / q_process,
                # keeping large documents out of those in-memory buffers. Parse
                # has already persisted the parsed body to full_docs (lightrag /
                # raw), so the re-read is guaranteed to find it.
                parsed_content_w = parsed_data_w.get("content", "") or ""
                status_doc_w.content_summary = get_content_summary(parsed_content_w)
                status_doc_w.content_length = len(parsed_content_w)

                # Persist the parse-stage outcome to doc_status now, before the
                # doc waits in q_analyze, so parse_end_time / parse_stage_skipped
                # reflect the actual end of parsing instead of only landing at the
                # ANALYZING transition via carry-over. content_hash is already
                # refreshed and duplicates are filtered out by this point.
                await self._upsert_doc_status_transition(
                    doc_id=doc_id_w,
                    status=DocStatus.PARSING,
                    status_doc=status_doc_w,
                    file_path=file_path_w,
                )

                # Drop the heavy body from the queue payload; q_analyze /
                # q_process now carry only lightweight metadata (blocks_path,
                # parse_format, flags). process_single_document re-reads the
                # body from full_docs by doc_id.
                parsed_data_w.pop("content", None)
                await ctx.q_analyze.put((doc_id_w, status_doc_w, parsed_data_w))
            except PipelineCancelledException:
                # Cancellation raised from inside the parse engine (future-
                # proofing — engines don't currently call _raise_if_cancelled,
                # but if they do, route through the same friendly message
                # path as the boundary check above instead of the generic
                # except block below.
                await self._mark_doc_cancelled_in_stage(
                    doc_id=doc_id_w,
                    status_doc=status_doc_w,
                    file_path=getattr(status_doc_w, "file_path", "unknown_source"),
                    stage_label="parse",
                    pipeline_status=ctx.pipeline_status,
                    pipeline_status_lock=ctx.pipeline_status_lock,
                )
            except Exception as e:
                logger.error(f"Parse worker failed ({engine}): {e}")
                # Mirror the pre-deferral enqueue-time error documents:
                # content_summary (when empty) + metadata error_type /
                # error_stage / parse_engine, so the WebUI list and detail
                # views describe the failure instead of showing a blank row.
                extra_fields_w, metadata_extra_w = doc_status_parse_failure_fields(
                    e,
                    status_doc=status_doc_w,
                    engine_hint=status_engine_w or resolved_engine_w or engine,
                )
                try:
                    await self._upsert_doc_status_transition(
                        doc_id=doc_id_w,
                        status=DocStatus.FAILED,
                        status_doc=status_doc_w,
                        file_path=getattr(status_doc_w, "file_path", "unknown_source"),
                        extra_fields=extra_fields_w,
                        metadata_extra=metadata_extra_w,
                    )
                except Exception as upsert_err:
                    # The storage backend may be unavailable too (e.g. the same
                    # outage that failed the parse). Don't re-raise — that would
                    # take down the worker — but log so the doc stuck in PARSING
                    # is diagnosable instead of failing silently.
                    logger.error(
                        f"Failed to record FAILED status for {doc_id_w}: {upsert_err}"
                    )
            finally:
                in_q.task_done()

    async def _analyze_worker(self, ctx: _BatchRunContext) -> None:
        """Layer 2 worker: run multimodal analysis (VLM) and feed q_process.

        Refreshes ``content_summary`` / ``content_length`` from the parsed
        body (pending_parse → lightrag / raw documents start with empty
        summary / zero length at enqueue) so PROCESSING / PROCESSED upserts
        end up with real values.
        """
        while True:
            item = await ctx.q_analyze.get()
            try:
                doc_id_w, status_doc_w, parsed_data_w = item
                file_path_w = getattr(status_doc_w, "file_path", "unknown_source")
                # Boundary cancellation check: same pattern as _parse_worker.
                # Items already past PARSING that are still queued for analyze
                # are short-circuited to FAILED here so the multimodal VLM
                # path is not entered after the user clicked cancel.
                if await self._cancellation_requested(
                    ctx.pipeline_status, ctx.pipeline_status_lock
                ):
                    await self._mark_doc_cancelled_in_stage(
                        doc_id=doc_id_w,
                        status_doc=status_doc_w,
                        file_path=file_path_w,
                        stage_label="analyze",
                        pipeline_status=ctx.pipeline_status,
                        pipeline_status_lock=ctx.pipeline_status_lock,
                    )
                    continue
                # content_summary / content_length were computed by the parse
                # worker (which held the body) and are already set on this
                # status_doc; the body is no longer carried through the queue,
                # and analyze_multimodal works off the on-disk sidecar
                # (blocks_path), not the body, so no re-read is needed here.
                # Stamp analyzing_start_time so per-stage durations stay
                # derivable from doc_status even after PROCESSED / FAILED;
                # carry-over preserves it across later upserts.
                if not isinstance(status_doc_w.metadata, dict):
                    status_doc_w.metadata = {}
                status_doc_w.metadata["analyzing_start_time"] = int(time.time())
                await self._upsert_doc_status_transition(
                    doc_id=doc_id_w,
                    status=DocStatus.ANALYZING,
                    status_doc=status_doc_w,
                    file_path=file_path_w,
                )
                analyzed = await self.analyze_multimodal(
                    doc_id=doc_id_w,
                    file_path=file_path_w,
                    parsed_data=parsed_data_w,
                    pipeline_status=ctx.pipeline_status,
                    pipeline_status_lock=ctx.pipeline_status_lock,
                )
                # Mirror analyze-stage outcome as a 3-way decision so the
                # ``analyzing_end_time`` stamp only ever lands on attempts
                # that genuinely completed:
                #   - ``analyzing_stage_skipped`` (set by analyze_multimodal at
                #     its three early-return branches: no blocks_path, blocks
                #     file missing, no i/t/e options) → user/config skipped;
                #     stamp the skipped flag.
                #   - ``multimodal_processed`` (set by analyze_multimodal only
                #     after the full processing loop succeeds) → genuine
                #     completion; stamp ``analyzing_end_time``.
                #   - Neither flag → analyze_multimodal soft-swallowed an
                #     exception (generic ``except Exception``) or hit a
                #     malformed/empty sidecar early return. Failure is not a
                #     skip AND not a completion, so write neither field.
                # The skipped/end_time pair is mutually exclusive. The two
                # outcome-bearing branches persist immediately below (before
                # the doc enters q_process) so analyzing_end_time /
                # analyzing_stage_skipped reflect the actual end of analysis
                # rather than only landing at the PROCESSING transition.
                if not isinstance(status_doc_w.metadata, dict):
                    status_doc_w.metadata = {}
                analyze_outcome_recorded = False
                if analyzed.pop("analyzing_stage_skipped", False):
                    status_doc_w.metadata["analyzing_stage_skipped"] = True
                    analyze_outcome_recorded = True
                elif analyzed.get("multimodal_processed"):
                    status_doc_w.metadata["analyzing_end_time"] = int(time.time())
                    analyze_outcome_recorded = True
                # Soft-failed attempts (neither flag) write nothing new, so skip
                # the extra upsert; PROCESSING will be their next doc_status write.
                if analyze_outcome_recorded:
                    await self._upsert_doc_status_transition(
                        doc_id=doc_id_w,
                        status=DocStatus.ANALYZING,
                        status_doc=status_doc_w,
                        file_path=file_path_w,
                    )
                await ctx.q_process.put((doc_id_w, status_doc_w, analyzed))
            except PipelineCancelledException:
                # In-flight cancellation surfaced from analyze_multimodal
                # (poll loop detected cancellation_requested mid-VLM).
                # Route through the friendly message path so error_msg and
                # history_messages match the boundary-check branch.
                await self._mark_doc_cancelled_in_stage(
                    doc_id=doc_id_w,
                    status_doc=status_doc_w,
                    file_path=getattr(status_doc_w, "file_path", "unknown_source"),
                    stage_label="analyze",
                    pipeline_status=ctx.pipeline_status,
                    pipeline_status_lock=ctx.pipeline_status_lock,
                )
            except Exception as e:
                # Mirror _parse_worker: failures here must transition the
                # document to FAILED with a diagnostic ``error_msg``, otherwise
                # MultimodalAnalysisError (raised by analyze_multimodal under
                # the new hard-failure contract) would leave the doc stuck in
                # ANALYZING forever.
                logger.error(f"Analyze worker failed: {e}")
                try:
                    await self._upsert_doc_status_transition(
                        doc_id=doc_id_w,
                        status=DocStatus.FAILED,
                        status_doc=status_doc_w,
                        file_path=getattr(status_doc_w, "file_path", "unknown_source"),
                        extra_fields={"error_msg": str(e)},
                    )
                except Exception as upsert_err:
                    # Mirror _parse_worker: log instead of swallowing so a
                    # storage write failure leaves the doc stuck in ANALYZING
                    # with a diagnosable trail rather than silently.
                    logger.error(
                        f"Failed to record FAILED status for {doc_id_w}: {upsert_err}"
                    )
            finally:
                ctx.q_analyze.task_done()

    async def _process_worker(self, ctx: _BatchRunContext) -> None:
        """Layer 3 worker: dispatch each ready document to single-doc processing."""
        while True:
            item = await ctx.q_process.get()
            try:
                doc_id_w, status_doc_w, parsed_data_w = item
                await self.process_single_document(
                    doc_id=doc_id_w,
                    status_doc=status_doc_w,
                    parsed_data=parsed_data_w,
                    ctx=ctx,
                )
            except Exception as e:
                # process_single_document handles its own per-doc failures; an
                # escape here means even the FAILED-status write failed (e.g.
                # the doc_status backend is down). Do NOT let the worker die —
                # that strands the remaining queued items and hangs
                # q_process.join() forever, wedging the pipeline busy. Route it
                # to the batch-abort path (same flag as IndexFlushError) and
                # keep draining so the batch winds down cleanly. CancelledError
                # is a BaseException, not caught here, so a normal worker
                # cancellation at batch end still propagates.
                logger.error(f"Unhandled error in process worker; aborting batch: {e}")
                logger.error(traceback.format_exc())
                async with ctx.pipeline_status_lock:
                    ctx.pipeline_status["cancellation_requested"] = True
                    ctx.pipeline_status["cancellation_reason"] = "internal_error"
                    ctx.pipeline_status["cancellation_detail"] = (
                        f"process worker unhandled error: {e}"
                    )
            finally:
                ctx.q_process.task_done()

    # ============================================================
    # Single-document state machine
    # ============================================================

    async def process_single_document(
        self,
        *,
        doc_id: str,
        status_doc: DocProcessingStatus,
        parsed_data: dict[str, Any],
        ctx: _BatchRunContext,
    ) -> None:
        """Single-document state machine: chunking → KG extraction → merge.

        Always invoked from ``_process_worker`` with ``parsed_data`` already
        populated by ``_parse_worker`` + ``_analyze_worker``.  Drives the
        PROCESSING → PROCESSED state machine, with FAILED fallbacks at both
        the extract and merge stage boundaries.
        """
        from lightrag.parser.routing import parse_process_options

        file_path = resolve_doc_file_path(status_doc=status_doc)
        current_file_number = 0
        file_extraction_stage_ok = False
        process_start_time = int(time.time())
        first_stage_tasks: list[asyncio.Task] = []
        entity_relation_task: asyncio.Task | None = None
        chunks: dict[str, Any] = {}
        content_data: dict[str, Any] | None = None
        extraction_meta: dict[str, Any] = {}
        chunk_results: list = []
        doc_process_opts = parse_process_options("")

        def get_failed_chunk_snapshot() -> tuple[list[str], int]:
            if chunks:
                chunk_ids = list(chunks.keys())
                return chunk_ids, len(chunk_ids)
            return chunk_fields_from_status_doc(status_doc)

        async with ctx.semaphore:
            try:
                # Resolve file_path from full_docs before honoring a queued
                # cancellation so corrupted doc_status placeholders do not
                # get written back again during retry/cancel flows.
                content_data = await self.full_docs.get_by_id(doc_id)
                if content_data:
                    file_path = resolve_doc_file_path(
                        status_doc=status_doc,
                        content_data=content_data,
                    )
                    status_doc.file_path = file_path

                # Check for cancellation before starting document processing.
                # file_path is resolved before this check so queued documents
                # do not lose their source path on early cancellation.
                await self._raise_if_cancelled(
                    ctx.pipeline_status, ctx.pipeline_status_lock
                )

                async with ctx.pipeline_status_lock:
                    ctx.processed_count += 1
                    current_file_number = ctx.processed_count
                    ctx.pipeline_status["cur_batch"] = ctx.processed_count

                    log_message = (
                        f"Extracting stage {current_file_number}/"
                        f"{ctx.total_files}: {file_path}"
                    )
                    logger.info(log_message)
                    ctx.pipeline_status["history_messages"].append(log_message)
                    log_message = f"Processing d-id: {doc_id}"
                    logger.info(log_message)
                    ctx.pipeline_status["latest_message"] = log_message
                    ctx.pipeline_status["history_messages"].append(log_message)

                    # Prevent memory growth: keep only latest 5000 messages
                    # when exceeding 10000.  Trim in place so Manager.list-
                    # backed shared state remains appendable and visible
                    # across processes.
                    if len(ctx.pipeline_status["history_messages"]) > 10000:
                        logger.info(
                            f"Trimming pipeline history from {len(ctx.pipeline_status['history_messages'])} to 5000 messages"
                        )
                        del ctx.pipeline_status["history_messages"][:-5000]

                # The parsed body is no longer carried through q_analyze /
                # q_process (it would pin large documents in memory). Re-read it
                # from full_docs (already fetched into content_data above) and
                # strip the lightrag marker according to the stored parse_format
                # — parse persisted the body for every engine before enqueue.
                content = strip_lightrag_doc_prefix(
                    (content_data or {}).get("content"),
                    (content_data or {}).get("parse_format"),
                )

                # Decode per-document processing options once; later stages
                # (multimodal hook / KG extraction) re-read them from
                # full_docs as well.
                doc_process_opts = parse_process_options(
                    (content_data or {}).get("process_options", "")
                )

                # Resume guard: if content was already extracted under
                # earlier process_options, purge stale chunks + KG before
                # rebuilding.
                await self._purge_stale_extraction_if_resuming(
                    doc_id=doc_id,
                    status_doc=status_doc,
                    file_path=file_path,
                    content_data=content_data,
                    pipeline_status=ctx.pipeline_status,
                    pipeline_status_lock=ctx.pipeline_status_lock,
                )

                # Chunker dispatch is driven by whether ``process_options``
                # explicitly named a chunking strategy:
                #   - Explicit selector (F/R/V/P present in the raw
                #     options string): dispatch to a chunker that
                #     follows the standardized file-chunker contract
                #     ``(tokenizer, content, chunk_token_size, *,
                #     <strategy kwargs>)``, with kwargs supplied from
                #     the per-doc ``chunk_options`` snapshot persisted
                #     at enqueue time.
                #   - No selector supplied: honor the
                #     externally-customizable ``self.chunking_func``
                #     with its legacy 6-arg signature so existing
                #     callers (typically :meth:`ainsert` for raw text)
                #     keep working unchanged.  Legacy callers still
                #     read parameters from ``chunk_options`` first
                #     (per-doc snapshot), with ctx values as fallback
                #     for already-enqueued docs predating chunk_options.
                chunk_opts = (content_data or {}).get("chunk_options")
                if not isinstance(chunk_opts, dict) or not chunk_opts:
                    # Backwards compatibility: rows enqueued before the
                    # chunk_options snapshot was added fall back to a
                    # fresh build from current addon_params['chunker'],
                    # scoped to the per-doc strategy decoded above so
                    # the slim shape stays consistent with newly
                    # enqueued rows.  F-strategy split args fall back
                    # to whatever lives in
                    # ``addon_params['chunker']['fixed_token']``;
                    # runtime overrides are an ainsert-time concern and
                    # don't apply at process time for legacy rows.
                    from lightrag.parser.routing import resolve_chunk_options

                    chunk_opts = resolve_chunk_options(
                        self.addon_params, process_options=doc_process_opts
                    )
                resolved_chunk_size = int(
                    chunk_opts.get("chunk_token_size") or self.chunk_token_size
                )

                # Captured per-strategy below; persisted to
                # ``doc_status.metadata['chunk_opts']`` via ``extraction_meta``
                # so admin/list APIs can see the actual chunker params used.
                chunk_opts_str: str = ""

                if doc_process_opts.chunking_explicit:
                    from lightrag.chunker import (
                        chunking_by_fixed_token,
                        chunking_by_paragraph_semantic,
                        chunking_by_recursive_character,
                        chunking_by_semantic_vector,
                    )

                    strategy = doc_process_opts.chunking
                    if strategy == "P":
                        # P carries its own ``chunk_token_size`` (CHUNK_P_SIZE
                        # env or ``addon_params['chunker']['paragraph_semantic']``);
                        # pop it out of the kwargs so we don't pass it
                        # both positionally and via ``**`` splat (which
                        # would TypeError).  Unlike R/V, ``default_chunker_config``
                        # always populates this slot — falling back to
                        # ``resolved_chunk_size`` (global CHUNK_SIZE) here is
                        # only a safety net for snapshots predating that
                        # change; new docs always carry ``DEFAULT_CHUNK_P_SIZE``.
                        p_opts = dict(chunk_opts.get("paragraph_semantic") or {})
                        p_chunk_size = int(
                            p_opts.pop("chunk_token_size", resolved_chunk_size)
                        )
                        p_blocks_path = (
                            str(parsed_data.get("blocks_path") or "").strip() or None
                        )
                        chunk_opts_str = _format_chunking_params(p_chunk_size, p_opts)
                        logger.info(f"Chunking P: {chunk_opts_str}, doc_id: {doc_id}")
                        chunking_result = chunking_by_paragraph_semantic(
                            self.tokenizer,
                            content,
                            p_chunk_size,
                            blocks_path=p_blocks_path,
                            doc_id=doc_id,
                            **p_opts,
                        )
                    elif strategy == "R":
                        # R carries its own optional ``chunk_token_size``
                        # override (CHUNK_R_SIZE env or
                        # ``addon_params['chunker']['recursive_character']``);
                        # pop it out of the kwargs so we don't pass it
                        # both positionally and via ``**`` splat (which
                        # would TypeError).  Fall back to the shared
                        # top-level resolved size when unset.
                        r_opts = dict(chunk_opts.get("recursive_character") or {})
                        r_chunk_size = int(
                            r_opts.pop("chunk_token_size", resolved_chunk_size)
                        )
                        chunk_opts_str = _format_chunking_params(r_chunk_size, r_opts)
                        logger.info(f"Chunking R: {chunk_opts_str}, doc_id: {doc_id}")
                        chunking_result = chunking_by_recursive_character(
                            self.tokenizer,
                            content,
                            r_chunk_size,
                            **r_opts,
                        )
                    elif strategy == "V":
                        # V carries its own optional ``chunk_token_size``
                        # advisory ceiling override (CHUNK_V_SIZE env or
                        # ``addon_params['chunker']['semantic_vector']``);
                        # same pop-then-splat pattern as P/R.
                        v_opts = dict(chunk_opts.get("semantic_vector") or {})
                        v_chunk_size = int(
                            v_opts.pop("chunk_token_size", resolved_chunk_size)
                        )
                        chunk_opts_str = _format_chunking_params(v_chunk_size, v_opts)
                        logger.info(f"Chunking V: {chunk_opts_str}, doc_id: {doc_id}")
                        chunking_result = await chunking_by_semantic_vector(
                            self.tokenizer,
                            content,
                            v_chunk_size,
                            embedding_func=self.embedding_func,
                            **v_opts,
                        )
                    else:  # "F"
                        # F honors its own ``chunk_token_size`` override
                        # (``addon_params['chunker']['fixed_token']`` or a
                        # caller-supplied ``chunk_options``) exactly like
                        # R/V/P: pop it out of the kwargs so we don't pass it
                        # both positionally and via ``**`` splat (which would
                        # TypeError), falling back to the shared top-level
                        # resolved size when unset.
                        f_opts = dict(chunk_opts.get("fixed_token") or {})
                        f_chunk_size = int(
                            f_opts.pop("chunk_token_size", resolved_chunk_size)
                        )
                        chunk_opts_str = _format_chunking_params(f_chunk_size, f_opts)
                        logger.info(f"Chunking F: {chunk_opts_str}, doc_id: {doc_id}")
                        chunking_result = chunking_by_fixed_token(
                            self.tokenizer,
                            content,
                            f_chunk_size,
                            _emit_source_span=True,
                            **f_opts,
                        )
                else:
                    f_opts = chunk_opts.get("fixed_token") or {}
                    # Honor the F-strategy ``chunk_token_size`` override (from
                    # ``CHUNK_F_SIZE`` env or an explicit
                    # ``addon_params['chunker']['fixed_token']`` / per-doc
                    # ``chunk_options``) on this legacy path too, falling back
                    # to the shared top-level resolved size when unset.  This
                    # keeps ``LightRAG.ainsert`` — which intentionally does NOT
                    # pass a ``process_options`` selector (so the user's
                    # ``chunking_func`` still runs) — consistent with the
                    # explicit-F branch instead of silently ignoring
                    # ``fixed_token.chunk_token_size``.  ``f_opts`` is read
                    # field-by-field here (not splatted), so there is no
                    # positional/kwarg collision.
                    legacy_chunk_size = int(
                        f_opts.get("chunk_token_size", resolved_chunk_size)
                    )
                    chunk_opts_str = _format_chunking_params(
                        legacy_chunk_size,
                        {
                            "split_by_character": f_opts.get("split_by_character"),
                            "split_by_character_only": f_opts.get(
                                "split_by_character_only", False
                            ),
                            "overlap": f_opts.get(
                                "chunk_overlap_token_size",
                                self.chunk_overlap_token_size,
                            ),
                        },
                    )
                    logger.info(
                        f"Chunking F(legacy): {chunk_opts_str}, doc_id: {doc_id}"
                    )
                    from lightrag.chunker import chunking_by_token_size

                    # Only the unmodified default fixed-token chunker understands the
                    # private ``_emit_source_span`` kwarg; a user-supplied
                    # ``chunking_func`` must not receive it.
                    legacy_kwargs = {}
                    if self.chunking_func is chunking_by_token_size:
                        legacy_kwargs["_emit_source_span"] = True
                    chunking_result = self.chunking_func(
                        self.tokenizer,
                        content,
                        f_opts.get("split_by_character"),
                        f_opts.get("split_by_character_only", False),
                        f_opts.get(
                            "chunk_overlap_token_size",
                            self.chunk_overlap_token_size,
                        ),
                        legacy_chunk_size,
                        **legacy_kwargs,
                    )
                if inspect.isawaitable(chunking_result):
                    chunking_result = await chunking_result

                if not isinstance(chunking_result, (list, tuple)):
                    raise TypeError(
                        f"chunking_func must return a list or tuple of dicts, "
                        f"got {type(chunking_result)}"
                    )

                # Reflect the format actually persisted in full_docs.
                # Previously a structured-parse fallback always tagged
                # parse_format=raw, which silently mislabelled lightrag docs;
                # _build_mm_chunks_from_sidecars below gates on the persisted
                # format via the sidecar presence check, so the tag must
                # reflect what was actually stored.
                persisted_format = (
                    content_data.get("parse_format")
                    if isinstance(content_data, dict)
                    else FULL_DOCS_FORMAT_RAW
                ) or FULL_DOCS_FORMAT_RAW
                persisted_engine = (
                    content_data.get("parse_engine")
                    if isinstance(content_data, dict)
                    else None
                )
                extraction_meta = {
                    "parse_format": persisted_format,
                    # Shared resolver with the parse stage (_parse_worker), so a
                    # field already stamped at PARSING re-writes to the same
                    # value here — no value jump across the transition.
                    "parse_engine": resolve_doc_status_parse_engine(
                        persisted_format, persisted_engine
                    ),
                    "chunk_method": (
                        # Explicit selector in process_options: reflect
                        # the dispatched strategy.  ``fixed_token_fallback``
                        # is preserved as a defensive label in case a
                        # future selector char slips past the validator.
                        _CHUNKING_METHOD_LABELS.get(
                            doc_process_opts.chunking, "fixed_token_fallback"
                        )
                        if doc_process_opts.chunking_explicit
                        # No selector: chunking_func was invoked, which
                        # defaults to chunking_by_token_size but may be
                        # customized by the caller.
                        else "legacy_chunking_func"
                    ),
                    # Mirrors the chunking start log line (params portion only,
                    # without the strategy prefix or file path) so admins can
                    # see the actual chunker params used.  Carried across
                    # transitions via ``_DOC_STATUS_METADATA_CARRY_OVER_KEYS``.
                    "chunk_opts": chunk_opts_str,
                }

                blocks_path = str(parsed_data.get("blocks_path") or "").strip()
                if blocks_path:
                    max_order = -1
                    for ch in chunking_result:
                        if isinstance(ch, dict) and isinstance(
                            ch.get("chunk_order_index"), int
                        ):
                            max_order = max(max_order, int(ch["chunk_order_index"]))
                    # Default to "" (no modalities) when full_docs has no
                    # ``process_options`` key for this doc: a reinsert that
                    # omits i/t/e must NOT re-index stale successful sidecars
                    # left over from an earlier multimodal run. The builder's
                    # None branch is reserved for ad-hoc callers (unit tests)
                    # that intentionally want every modality considered.
                    mm_chunks = self._build_mm_chunks_from_sidecars(
                        doc_id=doc_id,
                        file_path=file_path,
                        blocks_path=blocks_path,
                        base_order_index=max_order + 1,
                        process_options=(content_data or {}).get("process_options")
                        or "",
                    )
                    if mm_chunks:
                        chunking_result = list(chunking_result) + mm_chunks
                        extraction_meta["mm_chunks"] = len(mm_chunks)

                # Final hard guard before embedding: split any oversize
                # chunk while preserving heading hierarchy metadata.
                if (
                    self.embedding_token_limit is not None
                    and self.embedding_token_limit > 0
                ):
                    original_chunk_count = len(chunking_result)
                    chunking_result = enforce_chunk_token_limit_before_embedding(
                        chunking_result=chunking_result,
                        tokenizer=self.tokenizer,
                        max_tokens=self.embedding_token_limit,
                    )
                    if len(chunking_result) != original_chunk_count:
                        logger.info(
                            "Applied hard fallback split before embedding for "
                            f"d-id: {doc_id}, chunks {original_chunk_count} -> {len(chunking_result)} "
                            f"(limit={self.embedding_token_limit})"
                        )
                        # Compact "pre -> post" summary mirrors the log
                        # middle segment.  Field is only present when a
                        # hard split actually occurred, so its presence
                        # alone signals the trigger.
                        extraction_meta["hard_fallback_split"] = (
                            f"{original_chunk_count} -> {len(chunking_result)}"
                        )

                # Backfill block provenance for F/R/V chunks (P already carries
                # sidecars; multimodal chunks too). Runs on the final, post-split
                # chunk list so each slice maps precisely to the block(s) its
                # content covers. Raises ChunkBlockMatchError -> doc FAILED when a
                # chunk cannot be located in blocks.jsonl.
                #
                # Gated to the built-in F/R/V strategies — or the legacy path only
                # when ``chunking_func`` is still the unmodified default fixed-token
                # chunker. A user-supplied ``chunking_func`` may emit summaries /
                # rewritten text that cannot be located in blocks.jsonl, which would
                # wrongly FAIL the document.
                if doc_process_opts.chunking_explicit:
                    sidecar_backfill_eligible = doc_process_opts.chunking in {
                        "F",
                        "R",
                        "V",
                    }
                else:
                    from lightrag.chunker import chunking_by_token_size

                    sidecar_backfill_eligible = (
                        self.chunking_func is chunking_by_token_size
                    )

                if blocks_path and sidecar_backfill_eligible:
                    from lightrag.sidecar import backfill_chunk_sidecars

                    backfill_chunk_sidecars(chunking_result, blocks_path)

                chunks = build_chunks_dict_from_chunking_result(
                    chunking_result, doc_id=doc_id, file_path=file_path
                )

                if not chunks:
                    logger.warning("No document chunks to process")

                process_start_time = int(time.time())

                await self._raise_if_cancelled(
                    ctx.pipeline_status, ctx.pipeline_status_lock
                )

                # Stage 1: persist doc_status PROCESSING + chunks in parallel.
                doc_status_task = asyncio.create_task(
                    self._upsert_doc_status_transition(
                        doc_id=doc_id,
                        status=DocStatus.PROCESSING,
                        status_doc=status_doc,
                        file_path=file_path,
                        extra_fields={
                            "chunks_count": len(chunks),
                            "chunks_list": list(chunks.keys()),
                        },
                        metadata_extra={
                            "process_start_time": process_start_time,
                            **extraction_meta,
                        },
                    )
                )
                chunks_vdb_task = asyncio.create_task(self.chunks_vdb.upsert(chunks))
                text_chunks_task = asyncio.create_task(self.text_chunks.upsert(chunks))
                first_stage_tasks = [
                    doc_status_task,
                    chunks_vdb_task,
                    text_chunks_task,
                ]
                entity_relation_task = None

                await asyncio.gather(*first_stage_tasks)

                # Stage 2: entity/relation extraction (after text_chunks are
                # saved).  When the user opted out via process_options '!',
                # skip extraction entirely; chunks remain in the vector
                # store so naive / mix retrieval still works.
                if doc_process_opts.skip_kg:
                    logger.info(
                        f"[skip_kg] process_options '!' set for d-id: {doc_id}; "
                        f"skipping entity/relation extraction"
                    )
                    chunk_results = []
                    extraction_meta["skip_kg"] = True
                else:
                    entity_relation_task = asyncio.create_task(
                        self._process_extract_entities(
                            chunks,
                            ctx.pipeline_status,
                            ctx.pipeline_status_lock,
                        )
                    )
                    chunk_results = await entity_relation_task
                file_extraction_stage_ok = True

            except Exception as e:
                pending_tasks = first_stage_tasks + (
                    [entity_relation_task] if entity_relation_task else []
                )
                await self._finalize_doc_failure(
                    doc_id=doc_id,
                    status_doc=status_doc,
                    file_path=file_path,
                    error=e,
                    stage_label="extract",
                    current_file_number=current_file_number,
                    total_files=ctx.total_files,
                    failed_chunks_snapshot=get_failed_chunk_snapshot(),
                    pending_tasks=pending_tasks,
                    metadata_extra={
                        "process_start_time": process_start_time,
                        "process_end_time": int(time.time()),
                    },
                    pipeline_status=ctx.pipeline_status,
                    pipeline_status_lock=ctx.pipeline_status_lock,
                )

            # Concurrency is controlled by keyed lock for individual
            # entities and relationships.
            if file_extraction_stage_ok:
                try:
                    await self._raise_if_cancelled(
                        ctx.pipeline_status, ctx.pipeline_status_lock
                    )

                    # Use chunk_results from entity_relation_task.  When
                    # skip_kg is set, chunk_results is empty so there are no
                    # nodes/edges to merge — but we still need to flush the
                    # chunks_vdb / text_chunks writes (already done above)
                    # and reach PROCESSED.
                    if not doc_process_opts.skip_kg:
                        await merge_nodes_and_edges(
                            chunk_results=chunk_results,
                            knowledge_graph_inst=self.chunk_entity_relation_graph,
                            entity_vdb=self.entities_vdb,
                            relationships_vdb=self.relationships_vdb,
                            global_config=self._build_global_config(),
                            full_entities_storage=self.full_entities,
                            full_relations_storage=self.full_relations,
                            doc_id=doc_id,
                            pipeline_status=ctx.pipeline_status,
                            pipeline_status_lock=ctx.pipeline_status_lock,
                            llm_response_cache=self.llm_response_cache,
                            entity_chunks_storage=self.entity_chunks,
                            relation_chunks_storage=self.relation_chunks,
                            current_file_number=current_file_number,
                            total_files=ctx.total_files,
                            file_path=file_path,
                        )

                    # If another in-flight document already triggered an abort
                    # (e.g. a storage flush error set cancellation_requested),
                    # do not mark PROCESSED or re-run _insert_done here: the
                    # shared flush buffer is being torn down, so re-flushing
                    # would just re-raise the same error. Bail out as cancelled
                    # so this document is FAILED and retried on the next run.
                    await self._raise_if_cancelled(
                        ctx.pipeline_status, ctx.pipeline_status_lock
                    )

                    process_end_time = int(time.time())
                    await self._upsert_doc_status_transition(
                        doc_id=doc_id,
                        status=DocStatus.PROCESSED,
                        status_doc=status_doc,
                        file_path=file_path,
                        extra_fields={
                            "chunks_count": len(chunks),
                            "chunks_list": list(chunks.keys()),
                        },
                        metadata_extra={
                            "process_start_time": process_start_time,
                            "process_end_time": process_end_time,
                            **extraction_meta,
                        },
                    )

                    await self._insert_done()

                    async with ctx.pipeline_status_lock:
                        log_message = (
                            f"Completed processing file "
                            f"{current_file_number}/{ctx.total_files}: "
                            f"{file_path}"
                        )
                        logger.info(log_message)
                        ctx.pipeline_status["latest_message"] = log_message
                        ctx.pipeline_status["history_messages"].append(log_message)

                except Exception as e:
                    # A storage flush failure (raised by _insert_done) is not
                    # attributable to this document: index_done_callback flushes
                    # a buffer shared across concurrently-processed files. We
                    # cannot tell whose record failed, so continuing risks
                    # marking other in-flight files PROCESSED with missing data.
                    # Abort the whole batch via the cooperative cancellation
                    # flag, tagging it as an internal error with the driver name
                    # and root cause so it is distinguishable from a user cancel.
                    if isinstance(e, IndexFlushError):
                        async with ctx.pipeline_status_lock:
                            ctx.pipeline_status["cancellation_requested"] = True
                            ctx.pipeline_status["cancellation_reason"] = (
                                "internal_error"
                            )
                            ctx.pipeline_status["cancellation_detail"] = (
                                f"{e.storage_name}[{e.namespace}]: {e.__cause__}"
                            )
                        logger.error(
                            f"Aborting pipeline batch due to storage flush error: {e}"
                        )
                    await self._finalize_doc_failure(
                        doc_id=doc_id,
                        status_doc=status_doc,
                        file_path=file_path,
                        error=e,
                        stage_label="merge",
                        current_file_number=current_file_number,
                        total_files=ctx.total_files,
                        failed_chunks_snapshot=get_failed_chunk_snapshot(),
                        pending_tasks=[],
                        metadata_extra={
                            "process_start_time": process_start_time,
                            "process_end_time": int(time.time()),
                            **extraction_meta,
                        },
                        pipeline_status=ctx.pipeline_status,
                        pipeline_status_lock=ctx.pipeline_status_lock,
                    )

    async def _purge_stale_extraction_if_resuming(
        self,
        *,
        doc_id: str,
        status_doc: DocProcessingStatus,
        file_path: str,
        content_data: dict[str, Any] | None,
        pipeline_status: dict,
        pipeline_status_lock,
    ) -> None:
        """If the document already has extracted content, purge stale chunks
        and KG contributions before re-running chunking + entity extraction
        under the current ``process_options``.

        Mutates ``status_doc.chunks_list`` / ``chunks_count`` to reflect the
        purge so subsequent state-machine upserts don't write back stale IDs.
        Also emits an engine-mismatch warning when the filename hint disagrees
        with the stored ``parse_engine`` — the extracted content is the source
        of truth, so the user must delete + re-upload to switch engines.
        """
        content_already_extracted = isinstance(content_data, dict) and (
            (
                content_data.get("parse_format") == FULL_DOCS_FORMAT_LIGHTRAG
                and content_data.get("sidecar_location")
            )
            or (
                content_data.get("parse_format") == FULL_DOCS_FORMAT_RAW
                and (content_data.get("content") or "").strip()
            )
        )
        if not content_already_extracted:
            return

        from lightrag.parser.routing import normalize_parser_engine

        intended_engine, _ = resolve_file_parser_directives(file_path)
        # ``parse_engine`` may carry encoded params; compare bare engine names.
        stored_engine = normalize_parser_engine(content_data.get("parse_engine"))
        if intended_engine and stored_engine and intended_engine != stored_engine:
            log_message = (
                f"[resume] {doc_id}: filename hint / "
                f"LIGHTRAG_PARSER implies engine="
                f"{intended_engine!r} but full_docs "
                f"already has parse_engine="
                f"{stored_engine!r}; keeping the existing "
                f"extraction.  Delete + re-upload to "
                f"switch engines."
            )
            logger.warning(log_message)
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = log_message
                pipeline_status["history_messages"].append(log_message)

        # Order-preserving dedup; keep a list so it satisfies the storage delete
        # contract (``delete(ids: list[str])``) when passed down to purge.
        stored_chunk_ids = list(
            dict.fromkeys(
                chunk_id
                for chunk_id in (status_doc.chunks_list or [])
                if isinstance(chunk_id, str) and chunk_id
            )
        )
        if not stored_chunk_ids:
            return

        log_message = (
            f"[resume] {doc_id}: purging "
            f"{len(stored_chunk_ids)} chunk(s) and "
            f"associated KG entries from a previous run "
            f"before rebuilding under current "
            f"process_options"
        )
        logger.info(log_message)
        async with pipeline_status_lock:
            pipeline_status["latest_message"] = log_message
            pipeline_status["history_messages"].append(log_message)
        await self._purge_doc_chunks_and_kg(
            doc_id,
            stored_chunk_ids,
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
        )
        # The status_doc carries chunks_list / chunks_count from the prior
        # run; clear them so subsequent state-machine upserts don't write
        # back stale IDs.
        status_doc.chunks_list = []
        status_doc.chunks_count = 0

    # ============================================================
    # doc_status state-machine helpers (shared by all layers)
    # ============================================================

    async def _upsert_doc_status_transition(
        self,
        doc_id: str,
        status: DocStatus,
        status_doc: DocProcessingStatus,
        file_path: str,
        *,
        extra_fields: dict[str, Any] | None = None,
        metadata_extra: dict[str, Any] | None = None,
    ) -> None:
        """Single source of truth for doc_status state-transition upserts.

        Mirrors the field set used at every PARSING / ANALYZING / PROCESSING /
        PROCESSED / FAILED transition.  ``extra_fields`` carries
        ``chunks_count`` / ``chunks_list`` / ``error_msg``; ``metadata_extra``
        is forwarded to ``doc_status_transition_metadata`` so carry-over
        fields (e.g. ``process_options``) survive every state change.
        """
        payload: dict[str, Any] = {
            "status": status,
            "content_summary": status_doc.content_summary,
            "content_length": status_doc.content_length,
            "created_at": status_doc.created_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "file_path": file_path,
            "track_id": status_doc.track_id,
            "content_hash": status_doc.content_hash,
            "metadata": doc_status_transition_metadata(
                status_doc, extra=metadata_extra
            ),
        }
        if extra_fields:
            payload.update(extra_fields)
        await self.doc_status.upsert({doc_id: payload})

    async def _raise_if_cancelled(
        self,
        pipeline_status: dict,
        pipeline_status_lock,
    ) -> None:
        """Raise ``PipelineCancelledException`` if the user has requested cancel."""
        async with pipeline_status_lock:
            if pipeline_status.get("cancellation_requested", False):
                raise PipelineCancelledException("User cancelled")

    @staticmethod
    def _cancellation_label(pipeline_status: dict) -> str:
        """Human-readable cancel cause: internal error (with detail) vs user.

        Callers building cancellation messages use this so an internal abort
        (e.g. a storage flush failure) is not mislabeled as a user cancel.
        """
        if pipeline_status.get("cancellation_reason") == "internal_error":
            detail = pipeline_status.get("cancellation_detail") or "unknown"
            return f"Cancelled by internal error: {detail}"
        return "User cancelled"

    @staticmethod
    def _internal_halt_message(label: str) -> str:
        """Actionable halt message for an internal-error abort.

        Shared by the loop-top cancellation handler and the finally cleanup so
        the same wording surfaces whichever exit path the batch takes.
        """
        return (
            f"Pipeline halted on internal storage error ({label}). Resolve the "
            f"storage issue and restart processing; affected documents remain "
            f"queued (PENDING/FAILED)."
        )

    async def _cancellation_requested(
        self,
        pipeline_status: dict,
        pipeline_status_lock,
    ) -> bool:
        """Read-only cancellation check.

        Use this when a worker wants to branch on the flag (e.g. drain a queue
        item) instead of raising. Callers that prefer the exception style
        should use :meth:`_raise_if_cancelled` instead.
        """
        async with pipeline_status_lock:
            return bool(pipeline_status.get("cancellation_requested", False))

    async def _mark_doc_cancelled_in_stage(
        self,
        *,
        doc_id: str,
        status_doc: DocProcessingStatus,
        file_path: str,
        stage_label: str,
        pipeline_status: dict,
        pipeline_status_lock,
    ) -> None:
        """Mark a queued document FAILED with a 'User cancelled' message.

        Used by the PARSE and ANALYZE workers, which do not have the
        chunks-snapshot / pending-tasks bookkeeping that
        :meth:`_finalize_doc_failure` carries for the PROCESS stage. Also
        flushes the LLM response cache so any cache_ids written by completed
        sibling tasks (e.g. successful multimodal items inside a doc that is
        being cancelled) survive a server restart.
        """
        error_msg = (
            f"{self._cancellation_label(pipeline_status)} during "
            f"{stage_label}: {file_path}"
        )
        logger.warning(error_msg)
        async with pipeline_status_lock:
            pipeline_status["latest_message"] = error_msg
            pipeline_status["history_messages"].append(error_msg)
        if self.llm_response_cache:
            try:
                await self.llm_response_cache.index_done_callback()
            except Exception as persist_error:
                logger.error(f"Failed to persist LLM cache: {persist_error}")
        try:
            await self._upsert_doc_status_transition(
                doc_id=doc_id,
                status=DocStatus.FAILED,
                status_doc=status_doc,
                file_path=file_path,
                extra_fields={"error_msg": error_msg},
            )
        except Exception as exc:
            logger.error(f"Failed to mark cancelled doc {doc_id} as FAILED: {exc}")

    async def _finalize_doc_failure(
        self,
        *,
        doc_id: str,
        status_doc: DocProcessingStatus,
        file_path: str,
        error: BaseException,
        stage_label: str,
        current_file_number: int,
        total_files: int,
        failed_chunks_snapshot: tuple[list[str], int],
        pending_tasks: list[asyncio.Task],
        metadata_extra: dict[str, Any],
        pipeline_status: dict,
        pipeline_status_lock,
    ) -> None:
        """Common epilogue for an extract / merge stage failure.

        Logs the error (or cancellation), cancels any pending stage tasks,
        flushes the LLM response cache, and writes a FAILED status row that
        preserves the failed chunks snapshot and processing-time metadata.
        """
        if isinstance(error, PipelineCancelledException):
            cancel_label = self._cancellation_label(pipeline_status)
            # The cancel exceptions raised by the merge/summary stages hardcode a
            # generic "User cancelled during <stage>" message. When the batch was
            # actually aborted by an internal error (e.g. a storage outage), that
            # mislabels the cause. Swap the generic prefix for the reason-aware
            # label so doc_status records "Cancelled by internal error: <detail>
            # during <stage>" rather than "User cancelled during <stage>".
            raw = str(error)
            if raw.startswith("User cancelled"):
                doc_error_msg = f"{cancel_label}{raw[len('User cancelled') :]}"
            elif raw:
                doc_error_msg = f"{cancel_label}: {raw}"
            else:
                doc_error_msg = cancel_label
            if stage_label == "merge":
                error_msg = (
                    f"{cancel_label} during merge {current_file_number}/"
                    f"{total_files}: {file_path}"
                )
            else:
                error_msg = (
                    f"{cancel_label} {current_file_number}/{total_files}: {file_path}"
                )
            logger.warning(error_msg)
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = error_msg
                pipeline_status["history_messages"].append(error_msg)
        else:
            doc_error_msg = str(error)
            logger.error(traceback.format_exc())
            if stage_label == "merge":
                error_msg = (
                    f"Merging stage failed in document "
                    f"{current_file_number}/{total_files}: {file_path}"
                )
            else:
                error_msg = (
                    f"Failed to extract document "
                    f"{current_file_number}/{total_files}: {file_path}"
                )
            logger.error(error_msg)
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = error_msg
                pipeline_status["history_messages"].append(traceback.format_exc())
                pipeline_status["history_messages"].append(error_msg)

        for task in pending_tasks:
            if task and not task.done():
                task.cancel()

        if self.llm_response_cache:
            try:
                await self.llm_response_cache.index_done_callback()
            except Exception as persist_error:
                logger.error(f"Failed to persist LLM cache: {persist_error}")

        failed_chunks_list, failed_chunks_count = failed_chunks_snapshot
        await self._upsert_doc_status_transition(
            doc_id=doc_id,
            status=DocStatus.FAILED,
            status_doc=status_doc,
            file_path=file_path,
            extra_fields={
                "error_msg": doc_error_msg,
                "chunks_count": failed_chunks_count,
                "chunks_list": failed_chunks_list,
            },
            metadata_extra=metadata_extra,
        )

    # ============================================================
    # Parser internals
    # ============================================================

    async def _persist_parsed_full_docs(
        self,
        doc_id: str,
        record: dict[str, Any],
    ) -> str | None:
        """Write a parse-result record to ``full_docs`` and sync ``content_hash``.

        Computes ``content_hash`` from the actual extracted body so subsequent
        ``get_doc_by_content_hash`` lookups can dedupe across pending_parse
        records that did not have a hash at enqueue time. Also patches the
        existing ``doc_status`` row so both storages stay aligned on
        ``content_hash``.

        The original ``pending_parse`` record carries metadata seeded at
        enqueue time (``process_options`` etc.) that downstream stages still
        need after parsing. ``full_docs`` upserts overwrite the entire row,
        so we merge the existing record with the new ``record`` payload
        before upserting: fresh fields from ``record`` (``content`` /
        ``parse_format`` / ``sidecar_location`` / ``parse_engine`` /
        ``update_time``) take precedence, while pre-existing fields are
        preserved.
        """
        # Strip C0 control/separator chars (incl. \x1c-\x1f FS/GS/RS/US) from the
        # parsed body before it lands in full_docs — this is the single
        # convergence point for every parser engine's persist. For RAW (legacy)
        # the full_docs content IS the chunk source, so this guarantees clean
        # chunks; for sidecar engines it is an idempotent backstop (the sidecar
        # writer already cleaned the same text). Done before content_hash so the
        # dedup hash is computed on the sanitized body. No-op for clean input.
        record_content = record.get("content")
        if isinstance(record_content, str):
            record = {**record, "content": strip_control_characters(record_content)}

        fmt = record.get("parse_format")
        content_hash: str | None = None
        # Hash the bare merged text (after stripping the ``{{LRdoc}}`` marker
        # for lightrag-format) so cross-filename dedup fires regardless of
        # whether the same body was ingested as raw text or via a sidecar.
        # ``strip_lightrag_doc_prefix`` is a no-op for non-lightrag formats.
        if fmt in (FULL_DOCS_FORMAT_RAW, FULL_DOCS_FORMAT_LIGHTRAG):
            content_hash = compute_text_content_hash(
                strip_lightrag_doc_prefix(record.get("content") or "", fmt)
            )

        existing = await self.full_docs.get_by_id(doc_id)
        if isinstance(existing, dict):
            payload = {**existing, **record}
        else:
            payload = dict(record)
        if content_hash:
            payload["content_hash"] = content_hash

        await self.full_docs.upsert({doc_id: payload})
        await self.full_docs.index_done_callback()

        if content_hash:
            existing_status = await self.doc_status.get_by_id(doc_id)
            if existing_status:
                patched = dict(existing_status)
                patched["content_hash"] = content_hash
                patched["updated_at"] = datetime.now(timezone.utc).isoformat()
                await self.doc_status.upsert({doc_id: patched})
        return content_hash

    # 异步函数：在文档解析完成之后，根据文本内容哈希进行去重检查。
    # 如果发现内容已存在，则将当前文档标记为失败（FAILED），避免重复处理和多余运算。
    # doc_id: 当前待检查的文档ID
    # status_doc: 当前文档的状态对象
    # file_path: 文档的源路径
    # content_hash: 解析后内容的 MD5 哈希值，用于唯一标识内容
    # content_length: 内容长度
    # content_data: 提取出的附加元数据
    # pipeline_status: 用于监控全局处理状态的字典
    # pipeline_status_lock: 并发保护锁
    async def _mark_duplicate_after_parse(
        self,
        doc_id: str,
        status_doc: DocProcessingStatus,
        file_path: str,
        content_hash: str | None,
        content_length: int,
        content_data: dict[str, Any] | None = None,
        pipeline_status: dict | None = None,
        pipeline_status_lock: asyncio.Lock | None = None,
    ) -> bool:
        """检查解析后的内容哈希是否与已存在的文档重复，若重复则停止后续处理并更新状态为失败。"""
        # 如果哈希值为空，说明内容未解析成功或无法哈希，不作去重，返回 False。
        if not content_hash:
            return False

        # 调用 get_duplicate_doc_by_content_hash 辅助函数在 doc_status 数据库里匹配已有相同哈希且非当前文档的记录。
        match = await get_duplicate_doc_by_content_hash(
            self.doc_status, content_hash, doc_id
        )
        # 如果没有匹配项，说明这是一份全新的文本，无需去重，返回 False。
        if not match:
            return False

        # 如果找到匹配项，解包获取原始文档 ID 以及原始文档数据。
        original_doc_id, original_doc = match
        # 获取原文档的 track_id（跟踪ID）和当前的 status（处理状态，如 PROCESSED）。
        original_track_id = doc_status_field(original_doc, "track_id", "")
        original_status = doc_status_field(original_doc, "status", "unknown")
        # 获取当前时间的 ISO 格式字符串。
        now = datetime.now(timezone.utc).isoformat()
        # 构建错误提示消息，告诉用户同一文本已经被不同的文件名上传过了。
        message = (
            "Identical content already exists under another filename. "
            f"Original doc_id: {original_doc_id}, Status: {original_status}"
        )

        # 在 doc_status 中更新当前文档的记录，将其状态标为 FAILED 失败。
        await self.doc_status.upsert(
            {
                doc_id: {
                    "status": DocStatus.FAILED, # 标记状态为失败。
                    "content_summary": (
                        f"[DUPLICATE:content_hash] Original document: {original_doc_id}"
                    ),
                    "content_length": content_length,
                    "chunks_count": 0,
                    "chunks_list": [],
                    "created_at": status_doc.created_at,
                    "updated_at": now,
                    "file_path": file_path,
                    "track_id": status_doc.track_id,
                    "content_hash": content_hash,
                    "error_msg": message, # 详细的错误/查重说明。
                    "metadata": doc_status_transition_metadata(
                        status_doc,
                        extra={
                            "is_duplicate": True,
                            "duplicate_kind": "content_hash",
                            "original_doc_id": original_doc_id,
                            "original_track_id": original_track_id,
                        },
                    ),
                }
            }
        )
        try:
            await self.full_docs.delete([doc_id])
            await self.full_docs.index_done_callback()
        except Exception as e:
            logger.warning(f"Failed to remove duplicate full_docs entry {doc_id}: {e}")

        source_path = _call_source_file_resolver(
            self,
            file_path,
            source_file=_read_source_file(content_data),
        )
        archived = await archive_source_after_full_docs_sync(source_path)
        archive_msg = f"; archived to {archived}" if archived else ""
        warning = f"Duplicate content skipped after parsing: {file_path}{archive_msg}"
        logger.warning(warning)
        if pipeline_status is not None and pipeline_status_lock is not None:
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = warning
                pipeline_status["history_messages"].append(warning)
        return True

    def _resolve_source_file_for_parser(
        self,
        file_path: str,
        *,
        source_file: str | None = None,
        parser_engine: str | None = None,
    ) -> str:
        """Resolve a readable source file path for parser upload.

        ``file_path`` is the canonical stored basename. Pending-parse records
        may also carry ``source_file`` with the real uploaded/scanned
        basename, including parser hints.
        """
        candidates: list[Path] = []
        roots: list[Path] = []

        def _add_candidate(path_value: Any) -> None:
            raw = str(path_value or "").strip()
            if not raw:
                return
            path = Path(raw)
            candidates.append(path)
            if path.parent != Path("."):
                roots.append(path.parent)
                roots.append(path.parent / PARSED_DIR_NAME)
                candidates.append(path.parent / PARSED_DIR_NAME / path.name)

        _add_candidate(file_path)

        p = Path(file_path)
        name = p.name
        source_name = Path(str(source_file or "").strip()).name
        input_path = input_dir_path()
        # API ``DocumentManager`` scopes its input dir to
        # ``<base_input_dir>/<workspace>/`` (see DocumentManager.__init__);
        # check that location first so files uploaded into a workspace
        # subdirectory resolve correctly. ``self.workspace`` is empty when
        # no workspace is configured, in which case these candidates
        # collapse to the base candidates that follow.
        workspace = getattr(self, "workspace", "") or ""
        if workspace:
            candidates.append(input_path / workspace / name)
            candidates.append(input_path / workspace / PARSED_DIR_NAME / name)
            roots.append(input_path / workspace)
            roots.append(input_path / workspace / PARSED_DIR_NAME)
        candidates.append(input_path / name)
        candidates.append(input_path / PARSED_DIR_NAME / name)
        roots.append(input_path)
        roots.append(input_path / PARSED_DIR_NAME)

        # Common local defaults used by API server.
        cwd = Path.cwd()
        if workspace:
            candidates.append(cwd / "inputs" / workspace / name)
            candidates.append(cwd / "inputs" / workspace / PARSED_DIR_NAME / name)
            roots.append(cwd / "inputs" / workspace)
            roots.append(cwd / "inputs" / workspace / PARSED_DIR_NAME)
        candidates.extend(
            [
                cwd / "inputs" / name,
                cwd / "inputs" / PARSED_DIR_NAME / name,
                cwd / PARSED_DIR_NAME / name,
            ]
        )
        roots.extend(
            [
                cwd / "inputs",
                cwd / "inputs" / PARSED_DIR_NAME,
                cwd / PARSED_DIR_NAME,
            ]
        )

        if source_name:
            candidates = [root / source_name for root in roots] + candidates

        seen_candidates: set[Path] = set()
        for candidate in candidates:
            if candidate in seen_candidates:
                continue
            seen_candidates.add(candidate)
            if candidate.exists() and candidate.is_file():
                return str(candidate)

        canonical_name = normalize_document_file_path(file_path)
        if has_known_document_source(canonical_name):
            matches: list[Path] = []
            seen_roots: set[Path] = set()
            for root in roots:
                if root in seen_roots:
                    continue
                seen_roots.add(root)
                if not root.exists() or not root.is_dir():
                    continue
                for candidate in sorted(root.iterdir(), key=lambda item: item.name):
                    if (
                        candidate.is_file()
                        and normalize_document_file_path(candidate.name)
                        == canonical_name
                    ):
                        matches.append(candidate)

            if source_name:
                for candidate in matches:
                    if candidate.name == source_name:
                        return str(candidate)
            if parser_engine:
                from lightrag.parser.routing import filename_parser_directives

                for candidate in matches:
                    hinted_engine, _ = filename_parser_directives(candidate.name)
                    if hinted_engine == parser_engine:
                        return str(candidate)
            if matches:
                return str(matches[0])
        return file_path

    # ============================================================
    # Multimodal / VLM
    # ============================================================

    async def analyze_multimodal(
        self,
        doc_id: str,
        file_path: str,
        parsed_data: dict[str, Any],
        *,
        process_options: str | None = None,
        pipeline_status: dict | None = None,
        pipeline_status_lock: Any | None = None,
    ) -> dict[str, Any]:
        """Phase 2: Multimodal analysis (VLM). Writes llm_analyze_result to LightRAG Document.

        Per-document ``i`` / ``t`` / ``e`` flags from
        ``full_docs.process_options`` decide which modalities are sent to the
        VLM.  Sidecars are always written by the parser regardless of these
        flags so toggling options later does not require re-parsing — only
        the ``llm_analyze_result`` payload is gated here.

        Per-item ``llm_analyze_result`` is recomputed and overwritten on each
        run for enabled modalities.  This lets operators fix VLM/EXTRACT
        configuration or prompt limits and retry without manually clearing
        prior failure markers from the sidecar.

        Args:
            process_options: Optional override that bypasses the
                ``full_docs.process_options`` lookup; primarily used by unit
                tests that exercise the VLM analysis path without going
                through the enqueue pipeline.
        """
        from lightrag.parser.routing import parse_process_options

        blocks_path = parsed_data.get("blocks_path")
        if not blocks_path:
            parsed_data["analyzing_stage_skipped"] = True
            return parsed_data

        block_file = Path(blocks_path)
        if not block_file.exists():
            parsed_data["analyzing_stage_skipped"] = True
            return parsed_data

        # Resolve which modalities the user opted into for this document.
        if process_options is None:
            try:
                content_data = await self.full_docs.get_by_id(doc_id) or {}
            except Exception:
                content_data = {}
            options_str = (
                content_data.get("process_options")
                if isinstance(content_data, dict)
                else ""
            ) or ""
        else:
            options_str = process_options
        process_opts = parse_process_options(options_str)
        if not (process_opts.images or process_opts.tables or process_opts.equations):
            logger.debug(
                f"[analyze_multimodal] no i/t/e options set for d-id: {doc_id}; "
                f"skipping VLM analysis"
            )
            parsed_data["analyzing_stage_skipped"] = True
            return parsed_data

        # Diagnose opt-in vs sidecar mismatch up-front so users investigating
        # "why did VLM not run on my images" see a one-line INFO per document
        # instead of silent skips.  Empty sidecars are a normal outcome
        # (some documents simply have no images/tables/equations), so this is
        # informational rather than a warning.
        sidecar_base = str(block_file)
        if sidecar_base.endswith(".blocks.jsonl"):
            sidecar_base = sidecar_base[: -len(".blocks.jsonl")]
        opt_in_missing: list[str] = []
        for opt_char, modality, suffix in (
            ("i", "drawings", ".drawings.json"),
            ("t", "tables", ".tables.json"),
            ("e", "equations", ".equations.json"),
        ):
            enabled = {
                "i": process_opts.images,
                "t": process_opts.tables,
                "e": process_opts.equations,
            }[opt_char]
            if enabled and not Path(sidecar_base + suffix).exists():
                opt_in_missing.append(f"{opt_char}:{modality}")
        if opt_in_missing:
            logger.info(
                f"[analyze_multimodal] {','.join(opt_in_missing)} sidecar empty: {doc_id}"
            )

        # Backfill sidecar `surrounding` for the enabled modalities just
        # before VLM consumption.  Universal coverage: native, MinerU,
        # Docling, and pre-existing LightRAG documents reused from disk
        # all go through this single entrypoint.  Idempotent: re-runs
        # overwrite with stable output given unchanged block content.
        enabled_modalities = {
            mod
            for mod, on in (
                ("drawings", process_opts.images),
                ("tables", process_opts.tables),
                ("equations", process_opts.equations),
            )
            if on
        }
        tokenizer = getattr(self, "tokenizer", None)
        if enabled_modalities and tokenizer is not None:
            try:
                from lightrag.multimodal_context import (
                    enrich_sidecars_with_surrounding,
                )

                enrich_counts = enrich_sidecars_with_surrounding(
                    blocks_path=str(block_file),
                    enabled_modalities=enabled_modalities,
                    tokenizer=tokenizer,
                )
                if any(enrich_counts.values()):
                    logger.info(
                        "[analyze_multimodal] "
                        + ", ".join(f"{k}={v}" for k, v in enrich_counts.items() if v)
                        + f" surrounding backfilled: {doc_id}"
                    )
            except Exception as enrich_err:
                logger.warning(
                    f"[analyze_multimodal] surrounding enrichment failed for "
                    f"d-id: {doc_id}, file: {file_path}: {enrich_err}"
                )

        try:
            lines = block_file.read_text(encoding="utf-8").splitlines()
            if not lines:
                return parsed_data
            meta = json.loads(lines[0])
            if not isinstance(meta, dict) or meta.get("type") != "meta":
                return parsed_data

            from lightrag.llm._vision_utils import (
                image_audit_metadata,
                image_cache_metadata,
                normalize_image_inputs,
                read_image_dimensions,
            )
            from lightrag.prompt_multimodal import (
                IMAGE_TYPE_ENUM,
                IMAGE_TYPE_FALLBACK,
                MULTIMODAL_PROMPTS,
                table_content_format_label,
            )
            from lightrag.constants import (
                DEFAULT_MM_ANALYSIS_PRIORITY,
                DEFAULT_MM_IMAGE_MIN_PIXEL,
                DEFAULT_SUMMARY_LANGUAGE,
            )

            global_config = self._build_global_config()
            addon_params = global_config.get("addon_params") or {}
            language = (
                global_config.get("_resolved_summary_language")
                or addon_params.get("language")
                or DEFAULT_SUMMARY_LANGUAGE
            )
            vlm_process_enable = bool(global_config.get("vlm_process_enable", False))
            max_image_bytes = max(
                256 * 1024,
                int(os.getenv("VLM_MAX_IMAGE_BYTES", str(5 * 1024 * 1024))),
            )
            min_image_pixel = max(
                1,
                int(os.getenv("VLM_MIN_IMAGE_PIXEL", str(DEFAULT_MM_IMAGE_MIN_PIXEL))),
            )
            # Multimodal analysis shares the entity-extraction cache flag
            # (both run with mode="default" — see handle_cache short-circuit
            # in lightrag.utils).  When the flag is off we must NOT save the
            # response either, otherwise stale cache entries would still
            # accumulate while reads are blocked.  cache_id attachment to
            # the sidecar item.llm_cache_list is likewise gated so a
            # disabled cache does not seed cache-cleanup metadata that
            # corresponds to entries that were never persisted.
            analysis_cache_enabled = bool(
                global_config.get("enable_llm_cache_for_entity_extract")
            )

            use_vlm_func = self.role_llm_funcs.get("vlm")
            use_extract_func = self.role_llm_funcs.get("extract")
            vlm_cache_identity = get_llm_cache_identity(global_config, role="vlm")
            extract_cache_identity = get_llm_cache_identity(
                global_config, role="extract"
            )

            _IMAGE_TYPE_VALUES = set(IMAGE_TYPE_ENUM)
            _VLM_RASTER_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}

            def _json_extract(text: str) -> dict[str, Any]:
                """Tolerant JSON object recovery.

                Mirrors :func:`lightrag.operate._process_json_extraction_result`
                so weaker models that emit ```json ... ``` fenced output,
                trailing commas, or unquoted keys are still salvageable.
                The order of attempts is:

                1. Strip a leading ```json fence if present.
                2. Hand the cleaned string to ``json_repair.loads`` (handles
                   minor structural slips like trailing commas).
                3. Fall back to a greedy ``{...}`` regex slice for outputs
                   that wrap the JSON object in prose, then re-run
                   ``json_repair.loads`` on the slice.

                String values in the recovered object are passed through
                ``repair_vlm_json_escape_damage``: models writing LaTeX
                inside JSON strings routinely under-escape backslashes
                (``"\\frac"`` is valid JSON meaning form feed + ``rac``),
                and this is the single choke point both fresh responses
                and cache hits flow through.
                """
                if not text:
                    return {}
                candidate = text.strip()
                fence_match = re.match(
                    r"^```(?:json)?\s*\n(.*?)\n```$",
                    candidate,
                    re.DOTALL | re.IGNORECASE,
                )
                if fence_match:
                    candidate = fence_match.group(1).strip()
                try:
                    obj = json_repair.loads(candidate)
                    if isinstance(obj, dict):
                        return repair_vlm_json_escape_damage_nested(obj)
                except Exception:
                    pass
                m = re.search(r"\{[\s\S]*\}", candidate)
                if m:
                    try:
                        obj = json_repair.loads(m.group(0))
                        if isinstance(obj, dict):
                            return repair_vlm_json_escape_damage_nested(obj)
                    except Exception:
                        pass
                return {}

            class _MMJSONConformanceError(Exception):
                """Raised only when an LLM/VLM response violates MM JSON schema."""

            def _required_json_string(
                parsed: dict[str, Any], prefix: str, field: str
            ) -> str:
                value = parsed.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise _MMJSONConformanceError(
                        f"{prefix}: missing or invalid field '{field}'"
                    )
                return value.strip()

            def _validate_drawing_analysis(
                item_id: str, parsed: dict[str, Any]
            ) -> dict[str, str]:
                prefix = f"drawings/{item_id}"
                name = _required_json_string(parsed, prefix, "name")
                description = _required_json_string(parsed, prefix, "description")
                type_value = _required_json_string(parsed, prefix, "type")
                if type_value not in _IMAGE_TYPE_VALUES:
                    type_value = IMAGE_TYPE_FALLBACK
                return {
                    "name": name,
                    "type": type_value,
                    "description": description,
                }

            def _validate_text_analysis(
                kind: str, item_id: str, parsed: dict[str, Any]
            ) -> dict[str, str]:
                prefix = f"{kind}/{item_id}"
                result_obj = {
                    "name": _required_json_string(parsed, prefix, "name"),
                    "description": _required_json_string(parsed, prefix, "description"),
                }
                if kind == "equation":
                    result_obj["equation"] = _required_json_string(
                        parsed, prefix, "equation"
                    )
                return result_obj

            async def _run_json_conformance_retry(
                prefix: str,
                cached: tuple[str, int] | None,
                call_model_once,
                validate_result,
            ) -> tuple[dict[str, str], str, bool]:
                """Retry once only for JSON/schema conformance failures.

                The first attempt may use the analysis cache.  If that cached
                response is malformed, bypass the cache on the retry so a good
                fresh response can overwrite the same cache key after success.
                """

                def _attempt(raw: Any, fresh: bool) -> tuple[dict[str, str], str, bool]:
                    text = str(raw)
                    return validate_result(_json_extract(text)), text, fresh

                use_cached_response = cached is not None
                first_text = (
                    cached[0] if use_cached_response else await call_model_once()
                )
                try:
                    return _attempt(first_text, fresh=not use_cached_response)
                except _MMJSONConformanceError as exc:
                    source = "cache" if use_cached_response else "model"
                    logger.warning(
                        f"[analyze_multimodal] {prefix}: invalid JSON schema "
                        f"from {source}; retrying once: {exc} "
                        f"(response snippet: {str(first_text)[:200]!r})"
                    )

                try:
                    return _attempt(await call_model_once(), fresh=True)
                except _MMJSONConformanceError as exc:
                    raise MultimodalAnalysisError(str(exc)) from exc

            def _normalize_text(value: Any) -> str:
                if value is None:
                    return ""
                if isinstance(value, str):
                    return value.strip()
                if isinstance(value, (list, tuple)):
                    return "\n".join(str(v).strip() for v in value if str(v).strip())
                return str(value).strip()

            def _captions_value(item_obj: dict[str, Any]) -> str:
                return _normalize_text(item_obj.get("caption")) or "n/a"

            def _footnotes_value(item_obj: dict[str, Any]) -> str:
                raw = item_obj.get("footnotes")
                if isinstance(raw, (list, tuple)):
                    joined = "; ".join(str(v).strip() for v in raw if str(v).strip())
                    return joined or "n/a"
                text = _normalize_text(raw)
                return text or "n/a"

            def _surrounding_value(item_obj: dict[str, Any], key: str) -> str:
                surrounding = item_obj.get("surrounding") or {}
                if not isinstance(surrounding, dict):
                    return "n/a"
                value = _normalize_text(surrounding.get(key))
                return value or "n/a"

            def _resolve_image_path(
                path_str: str | None, sidecar_dir: Path
            ) -> Path | None:
                if not path_str:
                    return None
                candidate = Path(path_str)
                if not candidate.is_absolute():
                    sidecar_candidate = sidecar_dir / path_str
                    if sidecar_candidate.exists() and sidecar_candidate.is_file():
                        candidate = sidecar_candidate
                if candidate.exists() and candidate.is_file():
                    return candidate
                return None

            def _failure_result(message: str) -> dict[str, Any]:
                return {
                    "analyze_time": int(time.time()),
                    "status": "failure",
                    "message": message,
                }

            def _skipped_result(message: str) -> dict[str, Any]:
                return {
                    "analyze_time": int(time.time()),
                    "status": "skipped",
                    "message": message,
                }

            async def _analyze_drawing(
                item_id: str, item: dict[str, Any], sidecar_dir: Path
            ) -> tuple[dict[str, Any], str | None]:
                path_str = (
                    item.get("path") or item.get("img_path") or item.get("image_path")
                )
                candidate = _resolve_image_path(path_str, sidecar_dir)
                if candidate is None:
                    return (
                        _skipped_result(f"image file not found: {path_str or 'n/a'}"),
                        None,
                    )
                ext = candidate.suffix.lower()
                if ext not in _VLM_RASTER_EXTS:
                    return (
                        _skipped_result(f"unsupported image format: {ext}"),
                        None,
                    )
                dims = read_image_dimensions(candidate)
                if dims is not None and (
                    dims[0] < min_image_pixel or dims[1] < min_image_pixel
                ):
                    return (
                        _skipped_result(
                            f"image width or height is smaller than {min_image_pixel}px"
                        ),
                        None,
                    )
                if not vlm_process_enable or use_vlm_func is None:
                    raise MultimodalAnalysisError(
                        f"drawings/{item_id}: VLM analysis required but "
                        "VLM role is not available "
                        "(VLM_PROCESS_ENABLE or vlm role config)"
                    )
                try:
                    raw = candidate.read_bytes()
                except OSError as exc:
                    raise MultimodalAnalysisError(
                        f"drawings/{item_id}: cannot read image {candidate}: {exc}"
                    ) from exc
                if not raw:
                    raise MultimodalAnalysisError(
                        f"drawings/{item_id}: image file is empty"
                    )
                if len(raw) > max_image_bytes:
                    return (
                        _skipped_result(
                            f"image too large: {len(raw)} bytes "
                            f"(limit {max_image_bytes})"
                        ),
                        None,
                    )
                mime, _ = mimetypes.guess_type(str(candidate))
                mime = mime or "image/png"
                img_payload = {
                    "base64": base64.b64encode(raw).decode("ascii"),
                    "mime_type": mime,
                    "source_id": item_id,
                    "source_file": str(candidate),
                    "modality": "image",
                    "doc_id": doc_id,
                }
                normalized_images = normalize_image_inputs([img_payload])
                prompt = MULTIMODAL_PROMPTS["image_analysis"].format(
                    language=language,
                    content="",
                    captions=_captions_value(item),
                    footnotes=_footnotes_value(item),
                    leading=_surrounding_value(item, "leading"),
                    trailing=_surrounding_value(item, "trailing"),
                    item_id=item_id,
                    file_path=file_path,
                )
                args_hash = compute_args_hash(
                    prompt,
                    "",
                    "",
                    serialize_llm_cache_identity(vlm_cache_identity),
                    _serialize_cache_variant({"type": "json_object"}),
                    _serialize_cache_variant(image_cache_metadata(normalized_images)),
                    "drawing",
                )
                cache_id = generate_cache_key("default", "analysis", args_hash)
                cached = await handle_cache(
                    self.llm_response_cache,
                    args_hash,
                    prompt,
                    mode="default",
                    cache_type="analysis",
                )

                async def _call_vlm_once() -> str:
                    try:
                        return await use_vlm_func(
                            prompt,
                            stream=False,
                            image_inputs=[img_payload],
                            response_format={"type": "json_object"},
                            _priority=DEFAULT_MM_ANALYSIS_PRIORITY,
                        )
                    except PipelineCancelledException:
                        raise
                    except Exception as exc:
                        raise MultimodalAnalysisError(
                            f"drawings/{item_id}: VLM call failed: {exc}"
                        ) from exc

                analysis_fields, result_text, fresh = await _run_json_conformance_retry(
                    f"drawings/{item_id}",
                    cached,
                    _call_vlm_once,
                    lambda parsed: _validate_drawing_analysis(item_id, parsed),
                )
                cache_id_to_attach: str | None = None
                if fresh and analysis_cache_enabled:
                    audit_blob = image_audit_metadata(normalized_images)
                    original_prompt = prompt + (
                        f"\n<vlm_images>"
                        f"{json.dumps(audit_blob, ensure_ascii=False)}"
                        "</vlm_images>"
                        if audit_blob
                        else ""
                    )
                    await save_to_cache(
                        self.llm_response_cache,
                        CacheData(
                            args_hash=args_hash,
                            content=str(result_text),
                            prompt=original_prompt,
                            mode="default",
                            cache_type="analysis",
                            chunk_id=None,
                        ),
                    )
                    cache_id_to_attach = cache_id
                elif not fresh:
                    # Cache hit: the entry exists, so attaching its id is
                    # safe (and necessary for document-delete cleanup).
                    cache_id_to_attach = cache_id
                return (
                    {
                        "name": analysis_fields["name"],
                        "type": analysis_fields["type"],
                        "description": analysis_fields["description"],
                        "analyze_time": int(time.time()),
                        "status": "success",
                        "message": "",
                    },
                    cache_id_to_attach,
                )

            async def _analyze_text_modality(
                kind: str, item_id: str, item: dict[str, Any]
            ) -> tuple[dict[str, Any], str | None]:
                if use_extract_func is None:
                    raise MultimodalAnalysisError(
                        f"{kind}/{item_id}: EXTRACT role is required but not configured"
                    )
                content_text = _normalize_text(item.get("content"))
                if not content_text:
                    if kind == "table":
                        # Defensive fallback for sidecars that still carry
                        # empty-bodied table items (e.g. produced by an older
                        # parser run, or by a parser that doesn't filter
                        # MinerU-style misidentified blanks). Don't abort the
                        # whole worker — record the skip and move on.
                        logger.warning(
                            f"[analyze_multimodal] table/{item_id}: missing "
                            f"table content; skipping analysis ({file_path})"
                        )
                        return (
                            _skipped_result("missing table content"),
                            None,
                        )
                    raise MultimodalAnalysisError(
                        f"{kind}/{item_id}: missing {kind} content"
                    )
                template = MULTIMODAL_PROMPTS[f"{kind}_analysis"]

                # A table item written by the sidecar writer ALWAYS carries a
                # valid ``format``; a missing/unknown one means a corrupt or
                # incompatible sidecar — fail loudly rather than guess.
                content_format = ""
                if kind == "table":
                    fmt = (item.get("format") or "").strip().lower()
                    if fmt not in ("html", "json"):
                        raise MultimodalAnalysisError(
                            f"table/{item_id}: missing or invalid table format "
                            f"{item.get('format')!r} ({file_path})"
                        )
                    content_format = table_content_format_label(fmt)

                def _render(content_value: str) -> str:
                    return template.format(
                        language=language,
                        content=content_value,
                        content_format=content_format,
                        captions=_captions_value(item),
                        footnotes=_footnotes_value(item),
                        leading=_surrounding_value(item, "leading"),
                        trailing=_surrounding_value(item, "trailing"),
                        item_id=item_id,
                        file_path=file_path,
                    )

                prompt = _render(content_text)

                # Cap the EXTRACT prompt at MAX_EXTRACT_INPUT_TOKENS by
                # trimming the (typically huge) sidecar `content` field — the
                # other slots (surrounding/captions/footnotes) already have
                # their own per-field caps upstream.  The cap is resolved
                # from the env var (falling back to
                # DEFAULT_MAX_EXTRACT_INPUT_TOKENS) so deployments can tune
                # it for their model's context window.
                tokenizer = getattr(self, "tokenizer", None)
                if tokenizer is not None:
                    from lightrag.constants import DEFAULT_MAX_EXTRACT_INPUT_TOKENS
                    from lightrag.multimodal_context import trim_content_to_budget

                    SAFETY_BUFFER = 256
                    max_extract_tokens = get_env_value(
                        "MAX_EXTRACT_INPUT_TOKENS",
                        DEFAULT_MAX_EXTRACT_INPUT_TOKENS,
                        int,
                    )
                    total_tokens = len(tokenizer.encode(prompt))
                    if max_extract_tokens > 0 and total_tokens > max_extract_tokens:
                        frame_tokens = len(tokenizer.encode(_render("")))
                        content_budget = (
                            max_extract_tokens - frame_tokens - SAFETY_BUFFER
                        )
                        if content_budget <= 0:
                            # The prompt template alone (with empty content)
                            # already exceeds the cap — no content trim can
                            # bring the request under the limit.  Fail this
                            # item rather than handing the LLM a payload we
                            # know will trigger ``context_length_exceeded``.
                            # Operators must raise MAX_EXTRACT_INPUT_TOKENS
                            # above the template frame for analysis to
                            # succeed; the document is reprocessable
                            # idempotently once the cap is widened.
                            raise MultimodalAnalysisError(
                                f"{kind}/{item_id}: prompt frame "
                                f"({frame_tokens} tokens) exceeds "
                                f"MAX_EXTRACT_INPUT_TOKENS "
                                f"({max_extract_tokens}); raise the cap"
                            )
                        trimmed, was_trimmed = trim_content_to_budget(
                            content_text,
                            kind=f"{kind}s",
                            max_tokens=content_budget,
                            tokenizer=tokenizer,
                        )
                        if was_trimmed:
                            prompt = _render(trimmed)
                            logger.warning(
                                f"[analyze_multimodal] {kind}/{item_id} "
                                f"content trimmed (prompt {total_tokens} "
                                f"→ fit {max_extract_tokens}, "
                                f"content_budget={content_budget})"
                            )
                        # Post-trim hard guard: ``trim_content_to_budget``
                        # is constrained by ``content_budget`` so the final
                        # prompt should fit within ``max_extract_tokens``;
                        # defend against tokenizer rounding / future template
                        # changes that could push it over.  Refuse the call
                        # rather than send an over-cap prompt to the LLM.
                        final_tokens = len(tokenizer.encode(prompt))
                        if final_tokens > max_extract_tokens:
                            raise MultimodalAnalysisError(
                                f"{kind}/{item_id}: trimmed prompt "
                                f"({final_tokens} tokens) still exceeds "
                                f"MAX_EXTRACT_INPUT_TOKENS "
                                f"({max_extract_tokens})"
                            )

                args_hash = compute_args_hash(
                    prompt,
                    "",
                    "",
                    serialize_llm_cache_identity(extract_cache_identity),
                    _serialize_cache_variant({"type": "json_object"}),
                    _serialize_cache_variant([]),
                    kind,
                )
                cache_id = generate_cache_key("default", "analysis", args_hash)
                cached = await handle_cache(
                    self.llm_response_cache,
                    args_hash,
                    prompt,
                    mode="default",
                    cache_type="analysis",
                )

                async def _call_extract_once() -> str:
                    try:
                        return await use_extract_func(
                            prompt,
                            stream=False,
                            response_format={"type": "json_object"},
                            _priority=DEFAULT_MM_ANALYSIS_PRIORITY,
                        )
                    except PipelineCancelledException:
                        raise
                    except Exception as exc:
                        raise MultimodalAnalysisError(
                            f"{kind}/{item_id}: EXTRACT call failed: {exc}"
                        ) from exc

                analysis_fields, result_text, fresh = await _run_json_conformance_retry(
                    f"{kind}/{item_id}",
                    cached,
                    _call_extract_once,
                    lambda parsed: _validate_text_analysis(kind, item_id, parsed),
                )
                result_obj: dict[str, Any] = {
                    "name": analysis_fields["name"],
                    "description": analysis_fields["description"],
                    "analyze_time": int(time.time()),
                    "status": "success",
                    "message": "",
                }
                if kind == "equation":
                    result_obj["equation"] = analysis_fields["equation"]
                cache_id_to_attach: str | None = None
                if fresh and analysis_cache_enabled:
                    await save_to_cache(
                        self.llm_response_cache,
                        CacheData(
                            args_hash=args_hash,
                            content=str(result_text),
                            prompt=prompt,
                            mode="default",
                            cache_type="analysis",
                            chunk_id=None,
                        ),
                    )
                    cache_id_to_attach = cache_id
                elif not fresh:
                    # Cache hit path (handle_cache already gated by flag):
                    # safe to surface the existing cache_id for cleanup.
                    cache_id_to_attach = cache_id
                return (result_obj, cache_id_to_attach)

            def _attach_cache_id(
                item_obj: dict[str, Any], cache_id: str | None
            ) -> None:
                if not cache_id:
                    return
                existing = item_obj.get("llm_cache_list")
                if not isinstance(existing, list):
                    existing = []
                if cache_id not in existing:
                    existing.append(cache_id)
                item_obj["llm_cache_list"] = existing

            async def _run_with_progress_log(coro, kind: str, item_id: str):
                """Append per-item completion log to pipeline_status the moment
                this single ``_analyze_*`` task finishes — not after the whole
                ``asyncio.gather`` batch returns — so the UI sees each
                drawing/table/equation result land in real time.

                Skipped items are demoted to debug-only logs and do NOT write
                pipeline_status — benign skips (image too small / wrong format
                / missing table body) otherwise flood the UI history for docs
                with many items. The per-item ``llm_analyze_result.message``
                still records why the item was skipped."""
                try:
                    result = await coro
                except Exception:
                    log_message = f"Analyzing {kind}/{item_id}: failed"
                    logger.warning(log_message)
                    if pipeline_status is not None and pipeline_status_lock is not None:
                        async with pipeline_status_lock:
                            pipeline_status["latest_message"] = log_message
                            pipeline_status["history_messages"].append(log_message)
                    raise
                result_obj = result[0] if isinstance(result, tuple) else {}
                is_success = (
                    isinstance(result_obj, dict)
                    and result_obj.get("status") == "success"
                )
                if is_success:
                    log_message = f"Analyzing  {kind}/{item_id}: ok"
                    logger.info(log_message)
                    if pipeline_status is not None and pipeline_status_lock is not None:
                        async with pipeline_status_lock:
                            pipeline_status["latest_message"] = log_message
                            pipeline_status["history_messages"].append(log_message)
                else:
                    logger.debug(f"Analyzing  {kind}/{item_id}: skipped")
                return result

            base_name = str(block_file)
            if base_name.endswith(".blocks.jsonl"):
                base_name = base_name[: -len(".blocks.jsonl")]
            sidecars = [
                (
                    Path(base_name + ".drawings.json"),
                    "drawings",
                    "drawing",
                    process_opts.images,
                ),
                (
                    Path(base_name + ".tables.json"),
                    "tables",
                    "table",
                    process_opts.tables,
                ),
                (
                    Path(base_name + ".equations.json"),
                    "equations",
                    "equation",
                    process_opts.equations,
                ),
            ]
            start_logged = False
            for sidecar_path, root_key, kind, enabled in sidecars:
                if not enabled or not sidecar_path.exists():
                    continue
                try:
                    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise MultimodalAnalysisError(
                        f"failed to read sidecar {sidecar_path}: {exc}"
                    ) from exc
                items = payload.get(root_key, {})
                if not isinstance(items, dict):
                    continue

                if (
                    items
                    and not start_logged
                    and pipeline_status is not None
                    and pipeline_status_lock is not None
                ):
                    async with pipeline_status_lock:
                        log_message = f"Analyzing multimodal: {doc_id}"
                        logger.info(log_message)
                        pipeline_status["latest_message"] = log_message
                        pipeline_status["history_messages"].append(log_message)
                    start_logged = True

                # Pre-schedule cancellation check: if the user cancelled
                # between _analyze_worker's boundary check and the moment
                # we are about to spawn VLM tasks for this sidecar, raise
                # here so no item task ever runs. Without this we'd briefly
                # create tasks and then cancel them on the very first poll
                # iteration — wasteful and harder to reason about.
                if pipeline_status is not None and pipeline_status_lock is not None:
                    await self._raise_if_cancelled(
                        pipeline_status, pipeline_status_lock
                    )

                task_meta: dict[asyncio.Task, tuple[str, dict]] = {}
                for item_id, item in items.items():
                    if not isinstance(item, dict):
                        continue
                    if kind == "drawing":
                        inner_coro = _analyze_drawing(
                            item_id, item, sidecar_path.parent
                        )
                    else:
                        inner_coro = _analyze_text_modality(kind, item_id, item)
                    task = asyncio.create_task(
                        _run_with_progress_log(inner_coro, kind, item_id)
                    )
                    task_meta[task] = (item_id, item)

                if not task_meta:
                    # No valid items in this sidecar — asyncio.wait([]) would
                    # ValueError, so skip the wait loop entirely.
                    continue

                # Fail-fast polling loop. Three trigger paths:
                #   1. an item task raises (e.g. MultimodalAnalysisError) →
                #      asyncio.wait returns early via FIRST_EXCEPTION;
                #   2. an item task raises PipelineCancelledException →
                #      same path, preserving the exception type;
                #   3. user clicks /cancel_pipeline mid-VLM → the
                #      cancellation_requested check at the top of the next
                #      poll iteration (≤ POLL_INTERVAL_SECONDS) fabricates
                #      a PipelineCancelledException.
                #
                # Do NOT add a watcher coroutine to the wait set: it would be
                # an infinite loop that stays pending when all items succeed,
                # preventing FIRST_EXCEPTION from ever returning.
                pending: set[asyncio.Task] = set(task_meta.keys())
                fail_fast_exc: BaseException | None = None
                POLL_INTERVAL_SECONDS = 0.5
                while pending:
                    if (
                        pipeline_status is not None
                        and pipeline_status_lock is not None
                        and await self._cancellation_requested(
                            pipeline_status, pipeline_status_lock
                        )
                    ):
                        fail_fast_exc = PipelineCancelledException(
                            "User cancelled during analyze"
                        )
                        break

                    done_now, pending = await asyncio.wait(
                        pending,
                        timeout=POLL_INTERVAL_SECONDS,
                        return_when=asyncio.FIRST_EXCEPTION,
                    )
                    for t in done_now:
                        if t.cancelled():
                            continue
                        texc = t.exception()
                        if texc is not None:
                            # Preserve original exception type so the
                            # _analyze_worker except dispatch can distinguish
                            # PipelineCancelledException from
                            # MultimodalAnalysisError.
                            fail_fast_exc = texc
                            break
                    if fail_fast_exc is not None:
                        break

                # If we broke early, cancel the still-running tasks.
                for t in pending:
                    t.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

                # Collect results — preserve completed successes so reprocess
                # can hit the LLM cache instead of re-running the VLM.
                for t, (item_id, item) in task_meta.items():
                    if t.cancelled():
                        item["llm_analyze_result"] = _failure_result("cancelled")
                        continue
                    texc = t.exception()
                    if texc is None:
                        result_obj, cache_id = t.result()
                        item["llm_analyze_result"] = result_obj
                        _attach_cache_id(item, cache_id)
                    elif isinstance(texc, PipelineCancelledException):
                        item["llm_analyze_result"] = _failure_result("cancelled")
                    elif isinstance(texc, MultimodalAnalysisError):
                        item["llm_analyze_result"] = _failure_result(str(texc))
                    else:
                        item["llm_analyze_result"] = _failure_result(
                            f"unexpected error: {texc}"
                        )

                try:
                    sidecar_path.write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                except OSError as exc:
                    logger.warning(
                        f"[analyze_multimodal] failed to write sidecar "
                        f"{sidecar_path}: {exc}"
                    )

                if fail_fast_exc is not None:
                    # Best-effort cache flush so any cache_ids written by
                    # already-completed sibling tasks survive a restart —
                    # otherwise the sidecar references cache rows that
                    # haven't been persisted yet. Mirrors
                    # _finalize_doc_failure's PROCESS-stage behaviour.
                    if self.llm_response_cache:
                        try:
                            await self.llm_response_cache.index_done_callback()
                        except Exception as persist_error:
                            logger.error(
                                f"Failed to persist LLM cache after analyze "
                                f"fail-fast: {persist_error}"
                            )
                    raise fail_fast_exc

            parsed_data["multimodal_processed"] = True
            logger.info(f"[analyze_multimodal] completed for d-id: {doc_id}")
        except PipelineCancelledException:
            # Must re-raise BEFORE the generic Exception handler below,
            # otherwise the doc would be returned as if analyze succeeded
            # and would advance to PROCESS instead of being marked FAILED.
            raise
        except MultimodalAnalysisError:
            raise
        except Exception as e:
            logger.warning(f"[analyze_multimodal] failed for d-id: {doc_id}: {e}")
        return parsed_data

    def _build_mm_chunks_from_sidecars(
        self,
        doc_id: str,
        file_path: str,
        blocks_path: str,
        base_order_index: int,
        process_options: str | None = None,
    ) -> list[dict[str, Any]]:
        """Build multimodal chunks from sidecars carrying analysis results.

        Only items whose ``llm_analyze_result.status == "success"`` produce
        chunks.  ``"skipped"`` items are silently ignored; ``"failure"``
        items raise :class:`MultimodalAnalysisError` so the document is
        marked failed (a failure should already have aborted the analyze
        phase — this is a defensive recheck).

        Each chunk follows the new schema: nested ``heading`` and
        ``sidecar`` dicts, no flat ``parent_headings`` / ``level`` /
        ``content_type`` fields.  ``llm_cache_list`` is merged from the
        underlying sidecar item so document deletion can clean up the
        ``cache_type="analysis"`` entries it created.

        ``process_options`` gates which modality sidecars are read: a
        document re-processed after opting out of ``i`` / ``t`` / ``e``
        must NOT pick up stale success results from a prior pass.  When
        ``None`` (e.g. ad-hoc unit tests), every modality is considered.

        Raises:
            MultimodalAnalysisError: when an item carries ``status="failure"``,
                or when the multimodal chunk cannot be fit under the
                extraction token budget even after truncating description
                to :data:`DEFAULT_MM_CHUNK_DESCRIPTION_MIN_TOKENS`.
        """
        from lightrag.constants import (
            DEFAULT_MAX_EXTRACT_INPUT_TOKENS,
            DEFAULT_MM_CHUNK_DESCRIPTION_MIN_TOKENS,
        )
        from lightrag.parser.routing import parse_process_options

        block_file = Path(blocks_path)
        if not block_file.exists():
            return []

        base = str(block_file)
        if base.endswith(".blocks.jsonl"):
            base = base[: -len(".blocks.jsonl")]

        if process_options is None:
            allowed = {"drawing", "table", "equation"}
        else:
            opts = parse_process_options(process_options)
            allowed = set()
            if opts.images:
                allowed.add("drawing")
            if opts.tables:
                allowed.add("table")
            if opts.equations:
                allowed.add("equation")

        sidecar_defs = [
            (root, Path(base + suffix), kind)
            for root, suffix, kind in (
                ("drawings", ".drawings.json", "drawing"),
                ("tables", ".tables.json", "table"),
                ("equations", ".equations.json", "equation"),
            )
            if kind in allowed
        ]

        mm_chunks: list[dict[str, Any]] = []
        order = base_order_index

        def _norm_str_list(v: Any) -> list[str]:
            if v is None:
                return []
            if isinstance(v, list):
                cleaned = (sanitize_text_for_encoding(str(x)) for x in v)
                return [s for s in cleaned if s]
            s = sanitize_text_for_encoding(str(v))
            return [s] if s else []

        def _norm_parent_headings(value: Any) -> list[str]:
            if not isinstance(value, list):
                return []
            cleaned = (sanitize_text_for_encoding(str(p or "")) for p in value)
            return [p for p in cleaned if p]

        def _build_heading_dict(item: dict[str, Any]) -> dict[str, Any] | None:
            heading_raw = item.get("heading")
            if isinstance(heading_raw, dict):
                heading_text = sanitize_text_for_encoding(
                    str(heading_raw.get("heading") or "")
                )
                parents = _norm_parent_headings(heading_raw.get("parent_headings"))
                try:
                    level = int(heading_raw.get("level") or 0)
                except (TypeError, ValueError):
                    level = 0
            else:
                heading_text = sanitize_text_for_encoding(str(heading_raw or ""))
                parents = _norm_parent_headings(item.get("parent_headings"))
                try:
                    level = int(item.get("level") or 0)
                except (TypeError, ValueError):
                    level = 0
            if not heading_text and not parents and level == 0:
                return None
            return {
                "level": level,
                "heading": heading_text,
                "parent_headings": parents,
            }

        def _render(
            kind: str,
            name: str,
            image_type: str,
            description: str,
            footnotes_joined: str,
            equation_body: str,
        ) -> str:
            # NOTE: the `[Image Name]` / `[Table Name]` / `[Equation Name]`
            # leading labels below are a contract consumed by
            # ``lightrag.operate._parse_mm_display_name`` (regex
            # ``_MM_DISPLAY_NAME_PATTERN``). If you rename or restructure
            # these labels, update that regex too, or relation descriptions
            # will silently fall back to sidecar ids. The
            # ``test_parse_mm_display_name_on_real_builder_output``
            # regression pins this contract end-to-end.
            if kind == "drawing":
                head = f"[Image Name]{name}\n[Image Type]{image_type}"
                footnote_label = "Image Footnotes"
            elif kind == "table":
                head = f"[Table Name]{name}"
                footnote_label = "Table Footnotes"
            else:  # equation
                head = f"{equation_body}\n[Equation Name]{name}"
                footnote_label = "Equation Footnotes"

            sections = [head, description]
            if footnotes_joined:
                sections.append(f"[{footnote_label}]{footnotes_joined}")
            return "\n\n".join(s for s in sections if s).strip()

        max_tokens = DEFAULT_MAX_EXTRACT_INPUT_TOKENS
        min_desc_tokens = DEFAULT_MM_CHUNK_DESCRIPTION_MIN_TOKENS

        for root_key, sidecar_path, kind in sidecar_defs:
            if not sidecar_path.exists():
                continue
            try:
                payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            items = payload.get(root_key, {})
            if not isinstance(items, dict):
                continue

            for local_idx, (item_id, item) in enumerate(items.items()):
                if not isinstance(item, dict):
                    continue

                analysis = item.get("llm_analyze_result")
                if not isinstance(analysis, dict):
                    continue
                status = analysis.get("status")
                if status == "skipped":
                    continue
                if status == "failure":
                    raise MultimodalAnalysisError(
                        f"{root_key}/{item_id}: llm_analyze_result.status='failure' "
                        f"({analysis.get('message') or 'no message'})"
                    )
                if status != "success":
                    # Treat unknown / legacy status as missing — no chunk.
                    continue

                # Sanitize every VLM-produced field: analysis results are
                # parsed from LLM JSON where unescaped LaTeX (e.g. "\frac")
                # decodes into control characters ("\f" -> \x0c). These
                # strings feed text_chunks, vector stores and — via the
                # multimodal entity injection in operate.extract_entities —
                # graph node/edge attributes, where XML-illegal characters
                # crash the GraphML flush.
                name = sanitize_text_for_encoding(str(analysis.get("name") or ""))
                description = sanitize_text_for_encoding(
                    str(analysis.get("description") or "")
                )
                equation_body = sanitize_text_for_encoding(
                    str(analysis.get("equation") or "")
                )
                image_type = sanitize_text_for_encoding(str(analysis.get("type") or ""))
                if not name:
                    raise MultimodalAnalysisError(
                        f"{root_key}/{item_id}: success result missing 'name'"
                    )
                if not description:
                    raise MultimodalAnalysisError(
                        f"{root_key}/{item_id}: success result missing 'description'"
                    )
                if kind == "drawing" and not image_type:
                    raise MultimodalAnalysisError(
                        f"drawings/{item_id}: success result missing 'type'"
                    )
                if kind == "equation" and not equation_body:
                    raise MultimodalAnalysisError(
                        f"equations/{item_id}: success result missing 'equation'"
                    )

                footnotes_list = _norm_str_list(item.get("footnotes"))
                footnotes_joined = "; ".join(footnotes_list)

                def _compose(desc: str) -> str:
                    return _render(
                        kind=kind,
                        name=name,
                        image_type=image_type,
                        description=desc,
                        footnotes_joined=footnotes_joined,
                        equation_body=equation_body,
                    )

                chunk_content = _compose(description)
                tokens = len(self.tokenizer.encode(chunk_content))
                if tokens > max_tokens:
                    # Truncate only the description, never name/type/equation.
                    desc_tokens = self.tokenizer.encode(description)
                    overflow = tokens - max_tokens
                    keep = max(min_desc_tokens, len(desc_tokens) - overflow)
                    while True:
                        truncated_desc = self.tokenizer.decode(desc_tokens[:keep])
                        chunk_content = _compose(truncated_desc)
                        tokens = len(self.tokenizer.encode(chunk_content))
                        if tokens <= max_tokens or keep <= min_desc_tokens:
                            break
                        keep = max(min_desc_tokens, keep - (tokens - max_tokens))
                    if tokens > max_tokens:
                        raise MultimodalAnalysisError(
                            f"{root_key}/{item_id}: multimodal chunk exceeds "
                            f"{max_tokens} tokens even after truncating description "
                            f"to {min_desc_tokens} tokens"
                        )

                if not chunk_content:
                    continue

                heading_dict = _build_heading_dict(item)
                sidecar_block = {
                    "type": kind,
                    "id": str(item_id),
                    "refs": [{"type": kind, "id": str(item_id)}],
                }
                cache_list = item.get("llm_cache_list")
                cache_list = (
                    [str(c) for c in cache_list if str(c).strip()]
                    if isinstance(cache_list, list)
                    else []
                )

                chunk_dict: dict[str, Any] = {
                    "chunk_id": f"{doc_id}-mm-{kind}-{local_idx:03d}",
                    "chunk_order_index": order,
                    "content": chunk_content,
                    "tokens": tokens,
                    "sidecar": sidecar_block,
                    "llm_cache_list": cache_list,
                }
                if heading_dict is not None:
                    chunk_dict["heading"] = heading_dict
                mm_chunks.append(chunk_dict)
                order += 1

        return mm_chunks
