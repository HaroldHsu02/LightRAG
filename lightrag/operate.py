"""
operate.py - LightRAG 核心操作模块

【文件作用】
这是 LightRAG 的核心操作文件，包含实体/关系提取和查询的主要逻辑。
主要功能包括：
1. 实体和关系提取（extract_entities）- 从文本中提取结构化知识
2. 知识图谱查询（kg_query）- 基于知识图谱的智能检索
3. 纯向量查询（naive_query）- 不使用知识图谱的直接向量搜索
4. 实体/关系合并（merge_nodes_and_edges）- 合并重复的实体和关系
5. 描述摘要（_handle_entity_relation_summary）- 使用 LLM 生成简洁描述

【核心概念】
- 实体（Entity）：文本中的人名、地名、组织、概念等
- 关系（Relationship）：实体之间的联系，如"张三 就职于 公司A"
- 知识图谱（Knowledge Graph）：用图结构存储实体和关系
- 向量嵌入（Embedding）：将文本转换为数值向量，用于相似度搜索
"""

# 启用延迟注解求值（允许在类型提示中使用前向引用）
from __future__ import annotations
# 导入 partial（偏函数）- 用于预填充函数参数
from functools import partial
# 导入 Path - 用于跨平台的文件路径操作
from pathlib import Path

# 导入 asyncio - Python 异步编程核心库
import asyncio
# 导入 json - 用于解析和生成 JSON 数据
import json
# 导入 re - 正则表达式库，用于文本模式匹配
import re
# 导入 json_repair - 修复格式不正确的 JSON（LLM 输出有时不是标准 JSON）
import json_repair
# 导入类型提示工具
from typing import Any, AsyncIterator, overload, Literal
# 导入 Counter（计数器）和 defaultdict（默认字典）
from collections import Counter, defaultdict

# 导入自定义异常
from lightrag.exceptions import (
    PipelineCancelledException,  # 管道取消异常（用户取消操作时抛出）
)
# 从工具模块导入各种辅助函数
from lightrag.utils import (
    logger,                    # 日志记录器（用于输出调试/信息/错误消息）
    compute_mdhash_id,         # 计算 MD5 哈希 ID（用于生成唯一标识符）
    Tokenizer,                 # 分词器（将文本分割成 token，用于计算长度）
    is_float_regex,            # 正则表达式判断是否为浮点数
    sanitize_and_normalize_extracted_text,  # 清理和规范化提取的文本
    sanitize_text_for_encoding,             # 清理文本以确保编码安全
    repair_vlm_json_escape_damage_nested,   # 修复 VLM 输出的 JSON 转义问题
    pack_user_ass_to_openai_messages,       # 将对话打包为 OpenAI 消息格式
    split_string_by_multi_markers,          # 按多个分隔符分割字符串
    truncate_list_by_token_size,            # 按 token 数量截断列表
    compute_args_hash,                      # 计算参数哈希（用于缓存键）
    handle_cache,                           # 处理缓存读取
    save_to_cache,                          # 保存到缓存
    CacheData,                              # 缓存数据类
    use_llm_func_with_cache,                # 带缓存的 LLM 调用
    get_env_value,                          # 获取环境变量值
    get_llm_cache_identity,                 # 获取 LLM 缓存标识
    serialize_llm_cache_identity,           # 序列化 LLM 缓存标识
    update_chunk_cache_list,                # 更新文本块缓存列表
    remove_think_tags,                      # 移除思维链标签
    pick_by_weighted_polling,               # 按权重轮询选择文本块
    pick_by_vector_similarity,              # 按向量相似度选择文本块
    process_chunks_unified,                 # 统一处理文本块
    safe_vdb_operation_with_exception,      # 安全的向量数据库操作
    create_prefixed_exception,              # 创建带前缀的异常
    fix_tuple_delimiter_corruption,         # 修复元组分隔符损坏
    convert_to_user_format,                 # 转换为用户友好的格式
    generate_reference_list_from_chunks,    # 从文本块生成引用列表
    apply_source_ids_limit,                 # 应用来源 ID 限制
    merge_source_ids,                       # 合并来源 ID
    make_relation_chunk_key,                # 生成关系-文本块键
    _cooperative_yield,                     # 协作式让出（防止长时间占用事件循环）
    performance_timing_log,                 # 性能计时日志
)
# 从基础模块导入抽象基类和数据结构
from lightrag.base import (
    BaseGraphStorage,      # 图存储抽象基类（存储知识图谱）
    BaseKVStorage,         # 键值存储抽象基类（存储文档、缓存等）
    BaseVectorStorage,     # 向量存储抽象基类（存储嵌入向量）
    TextChunkSchema,       # 文本块数据结构定义
    QueryParam,            # 查询参数数据类
    QueryResult,           # 查询结果数据类
    QueryContextResult,    # 查询上下文结果数据类
)
# 从文本块模式模块导入标题处理工具
from lightrag.chunk_schema import (
    HEADING_BREADCRUMB_SEP,           # 标题面包屑分隔符
    format_heading_context,           # 格式化标题上下文
    format_parent_headings,           # 格式化父级标题
    strip_internal_multimodal_markup_for_extraction,  # 移除多模态标记
)
# 导入提示词模板和解析工具
from lightrag.prompt import PROMPTS, resolve_entity_extraction_prompt_profile
# 导入各种默认配置常量
from lightrag.constants import (
    GRAPH_FIELD_SEP,                  # 图字段分隔符
    DEFAULT_MAX_ENTITY_TOKENS,        # 实体信息最大 token 数
    DEFAULT_MAX_EXTRACT_INPUT_TOKENS, # 提取输入最大 token 数
    DEFAULT_MAX_SECTION_CONTEXT_TOKENS, # 章节上下文最大 token 数
    DEFAULT_MAX_RELATION_TOKENS,      # 关系信息最大 token 数
    DEFAULT_MAX_TOTAL_TOKENS,         # 总上下文最大 token 数
    DEFAULT_QUERY_PRIORITY,           # 查询优先级
    DEFAULT_SUMMARY_PRIORITY,         # 摘要优先级
    DEFAULT_RELATED_CHUNK_NUMBER,     # 相关文本块数量
    DEFAULT_KG_CHUNK_PICK_METHOD,     # 知识图谱文本块选择方法
    DEFAULT_SUMMARY_LANGUAGE,         # 摘要语言
    SOURCE_IDS_LIMIT_METHOD_KEEP,     # 来源 ID 限制方法：保留
    SOURCE_IDS_LIMIT_METHOD_FIFO,     # 来源 ID 限制方法：先入先出
    DEFAULT_FILE_PATH_MORE_PLACEHOLDER, # 文件路径过多时的占位符
    DEFAULT_MAX_FILE_PATHS,           # 最大文件路径数
    DEFAULT_ENTITY_NAME_MAX_LENGTH,   # 实体名称最大长度
    DEFAULT_ENTITY_NAME_MAX_BYTES,    # 实体名称最大字节数
)
# 导入存储键锁工具（用于并发控制）
from lightrag.kg.shared_storage import get_storage_keyed_lock
# 导入时间模块（用于性能计时）
import time
# 导入 dotenv（用于加载 .env 环境变量文件）
from dotenv import load_dotenv

# 加载当前目录下的 .env 文件
# 允许每个 LightRAG 实例使用不同的 .env 配置
# 操作系统环境变量优先于 .env 文件
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)


# ==================== 辅助工具函数 ====================

def _get_relationship_vdb_timeout_seconds(global_config: dict[str, Any]) -> float:
    """获取关系向量数据库操作的防御性超时时间

    【为什么需要超时？】
    - 图存储（NetworkX）是内存操作，很快
    - 向量数据库需要调用嵌入 API 和远程 I/O，可能会卡住
    - 设置超时可以防止无限等待

    参数:
        global_config: 全局配置字典

    返回:
        float: 超时秒数（至少 120 秒）
    """
    # 获取配置的嵌入超时时间
    configured = global_config.get("default_embedding_timeout")
    try:
        base_timeout = float(configured)
    except (TypeError, ValueError):
        base_timeout = 30.0  # 默认 30 秒
    # 返回 3 倍基础超时，但至少 120 秒（避免慢速提供商的误报）
    return max(base_timeout * 3, 120.0)


def _format_relation_edge_label(edge_key: tuple[str, str] | list[str]) -> str:
    """格式化关系边的显示标签

    将 ("A", "B") 或 ["A", "B"] 格式化为 "A->B" 用于日志显示。

    参数:
        edge_key: 边的键（元组或列表形式）

    返回:
        str: 格式化后的标签，如 "A->B"
    """
    if isinstance(edge_key, tuple):
        left, right = edge_key
    else:
        left, right = edge_key[0], edge_key[1]
    return f"{left}->{right}"


def _truncate_entity_identifier(
    identifier: str,
    limit: int,
    chunk_key: str,
    identifier_role: str,
    byte_limit: int = DEFAULT_ENTITY_NAME_MAX_BYTES,
) -> str:
    """截断超过长度限制的实体标识符

    【为什么需要截断？】
    某些向量数据库（如 Milvus）对字段长度有限制。
    中文字符在 UTF-8 编码中占 3 个字节，所以 256 个中文字符可能超过 512 字节限制。

    参数:
        identifier: 实体名称/标识符
        limit: 字符数限制
        chunk_key: 文本块键（用于日志）
        identifier_role: 标识符角色（如 "entity" 或 "relation"）
        byte_limit: UTF-8 字节数限制

    返回:
        str: 截断后的标识符
    """
    # 计算字符长度和字节长度
    char_len = len(identifier)
    byte_len = len(identifier.encode("utf-8"))
    # 如果都在限制内，直接返回
    if char_len <= limit and byte_len <= byte_limit:
        return identifier

    # 先按字符数截断
    display_value = identifier[:limit]
    encoded = display_value.encode("utf-8")
    # 如果字节数仍超限，按字节截断（保证 UTF-8 有效性）
    if len(encoded) > byte_limit:
        display_value = encoded[:byte_limit].decode("utf-8", errors="ignore")
    # 记录警告日志（显示前 50 个字符作为预览）
    preview = identifier[:50]
    logger.warning(
        "%s: %s len %d chars / %d bytes > %d chars / %d bytes (Name: '%s...')",
        chunk_key,
        identifier_role,
        char_len,
        byte_len,
        limit,
        byte_limit,
        preview,
    )
    return display_value


def _truncate_section_context(
    heading_path: str,
    tokenizer: "Tokenizer | None",
    max_tokens: int,
) -> str:
    """截断章节上下文面包屑，确保不超过 token 预算

    【什么是章节上下文？】
    当文档有层级标题时（如 "第1章 > 1.1节 > 1.1.1小节"），
    这个路径帮助 LLM 理解文本块在文档中的位置。

    【为什么需要截断？】
    标题路径是额外添加的元数据，如果太长可能会超出 LLM 的上下文窗口。

    参数:
        heading_path: 标题路径（如 "第1章 > 1.1节 > 1.1.1小节"）
        tokenizer: 分词器（用于计算 token 数）
        max_tokens: 最大 token 数

    返回:
        str: 截断后的标题路径
    """
    # 如果没有路径、没有分词器或限制为 0，直接返回
    if not heading_path or tokenizer is None or max_tokens <= 0:
        return heading_path
    # 如果已经在限制内，直接返回
    if len(tokenizer.encode(heading_path)) <= max_tokens:
        return heading_path
    # 分割标题层级
    levels = heading_path.split(HEADING_BREADCRUMB_SEP)
    # 如果有 3 层或更多，压缩为 "第一层 → … → 最后一层"
    if len(levels) >= 3:
        heading_path = (
            f"{levels[0]}{HEADING_BREADCRUMB_SEP}…{HEADING_BREADCRUMB_SEP}{levels[-1]}"
        )
    # 最后保障：强制截断到 token 限制内
    tokens = tokenizer.encode(heading_path)
    if len(tokens) > max_tokens:
        ellipsis = "…"
        ellipsis_token_count = len(tokenizer.encode(ellipsis))
        if ellipsis_token_count <= max_tokens:
            # 尝试保留省略号
            for keep in range(max_tokens - ellipsis_token_count, -1, -1):
                candidate = tokenizer.decode(tokens[:keep]).rstrip() + ellipsis
                if len(tokenizer.encode(candidate)) <= max_tokens:
                    return candidate
        # 不保留省略号，直接截断
        for keep in range(max_tokens, -1, -1):
            candidate = tokenizer.decode(tokens[:keep]).rstrip()
            if len(tokenizer.encode(candidate)) <= max_tokens:
                return candidate
        return ""  # 实在无法容纳，返回空字符串
    return heading_path


def _truncate_vdb_content(content: str, global_config: dict, content_label: str) -> str:
    """截断向量存储内容，确保不超过嵌入模型的 token 限制

    【为什么需要截断？】
    嵌入模型有最大输入 token 限制（如 OpenAI 的 8192 tokens）。
    如果内容太长，嵌入 API 会报错。

    参数:
        content: 要截断的内容
        global_config: 全局配置（包含嵌入限制和分词器）
        content_label: 内容标签（用于日志）

    返回:
        str: 截断后的内容
    """
    # 空内容直接返回
    if not content:
        return content

    # 获取嵌入 token 限制和分词器
    embedding_token_limit = global_config.get("embedding_token_limit")
    tokenizer: Tokenizer | None = global_config.get("tokenizer")
    if embedding_token_limit is None or tokenizer is None:
        return content

    threshold = int(embedding_token_limit)
    if threshold <= 0:
        return content

    # 计算当前 token 数
    tokens = tokenizer.encode(content)
    if len(tokens) <= threshold:
        return content  # 在限制内，直接返回

    # 留一些余量（因为分词器行为可能与提供商略有不同）
    effective_limit = max(threshold - min(256, max(32, threshold // 16)), 1)
    truncated_content = tokenizer.decode(tokens[:effective_limit])
    logger.warning(
        "%s VDB content truncated from %d to %d tokens (embedding limit: %d)",
        content_label,
        len(tokens),
        effective_limit,
        threshold,
    )
    return truncated_content


# 多模态显示名称的正则表达式模式
# 匹配格式：[Image Name]xxx 或 [Table Name]xxx 或 [Equation Name]xxx
_MM_DISPLAY_NAME_PATTERN = re.compile(
    r"^\[(?:Image|Table|Equation) Name\](.+)$",
    flags=re.MULTILINE,  # 多行模式：^ 和 $ 匹配每行的开头/结尾
)


def _parse_mm_display_name(content: str, fallback: str) -> str:
    """从多模态文本块中解析友好名称

    【什么是多模态文本块？】
    当文档包含图片、表格、公式时，LightRAG 会将它们转换为文本描述。
    这些描述通常以 "[Image Name]xxx" 开头。

    参数:
        content: 多模态文本块内容
        fallback: 如果找不到名称，使用的回退值

    返回:
        str: 解析出的名称，或回退值
    """
    if content:
        match = _MM_DISPLAY_NAME_PATTERN.search(content)
        if match:
            candidate = match.group(1).strip()
            if candidate:
                return candidate
    return fallback


# ==================== 实体/关系描述摘要 ====================

async def _handle_entity_relation_summary(
    description_type: str,
    entity_or_relation_name: str,
    description_list: list[str],
    separator: str,
    global_config: dict,
    llm_response_cache: BaseKVStorage | None = None,
) -> tuple[str, bool]:
    """使用 Map-Reduce 方法处理实体/关系描述摘要

    【为什么需要摘要？】
    同一个实体可能在多个文档中被提及，每次提取都会产生一个描述。
    例如："张三" 可能有描述 ["张三是一位教授", "张三研究人工智能", "张三在北京工作"]
    这些描述需要合并成一个简洁的摘要："张三是一位在北京研究人工智能的教授"

    【Map-Reduce 策略】
    1. 如果总 token 数 < summary_context_size 且描述数 < force_llm_summary_on_merge，无需摘要
    2. 如果总 token 数 < summary_max_tokens，直接用 LLM 摘要
    3. 否则，将描述分成多个块，分别摘要，然后递归处理

    参数:
        description_type: 描述类型（"entity" 或 "relation"）
        entity_or_relation_name: 实体或关系的名称
        description_list: 要摘要的描述列表
        separator: 描述之间的分隔符
        global_config: 全局配置（包含分词器和各种限制）
        llm_response_cache: 可选的 LLM 响应缓存

    返回:
        tuple: (最终摘要字符串, 是否使用了 LLM)
    """
    # 处理空输入
    if not description_list:
        return "", False

    # 如果只有一个描述，直接返回（无需调用 LLM）
    # 仍然需要清理：从图节点读回的描述可能包含 XML 非法控制字符
    if len(description_list) == 1:
        return sanitize_text_for_encoding(description_list[0]), False

    # 获取配置参数
    tokenizer: Tokenizer = global_config["tokenizer"]
    summary_context_size = global_config["summary_context_size"]  # 摘要上下文大小
    summary_max_tokens = global_config["summary_max_tokens"]      # 摘要最大 token 数
    force_llm_summary_on_merge = global_config["force_llm_summary_on_merge"]  # 强制 LLM 摘要的阈值

    current_list = description_list[:]  # 复制列表，避免修改原始数据
    llm_was_used = False  # 跟踪整个过程中是否使用了 LLM

    # 迭代式 Map-Reduce 处理
    while True:
        # 计算当前列表的总 token 数（同时定期让出事件循环）
        total_tokens = 0
        desc_token_counts = []  # 缓存每个描述的 token 数，避免重复计算
        for i, desc in enumerate(current_list, start=1):
            tokens = len(tokenizer.encode(desc))
            desc_token_counts.append(tokens)
            total_tokens += tokens
            # 每处理 32 个描述让出一次事件循环（防止长时间占用）
            await _cooperative_yield(i, every=32)

        # 如果总长度在限制内，执行最终摘要
        if total_tokens <= summary_context_size or len(current_list) <= 2:
            if (
                len(current_list) < force_llm_summary_on_merge
                and total_tokens < summary_max_tokens
            ):
                # 无需 LLM，直接拼接描述
                final_description = sanitize_text_for_encoding(
                    separator.join(current_list)
                )
                return final_description if final_description else "", llm_was_used
            else:
                if total_tokens > summary_context_size and len(current_list) <= 2:
                    logger.warning(
                        f"Summarizing {entity_or_relation_name}: Oversize description found"
                    )
                # 最终摘要 - 将使用 LLM
                final_summary = await _summarize_descriptions(
                    description_type,
                    entity_or_relation_name,
                    current_list,
                    global_config,
                    llm_response_cache,
                )
                return final_summary, True  # LLM was used for final summarization

        # 需要分块处理 - Map 阶段
        # 确保每个块至少有 2 个描述，以保证进度
        chunks = []           # 存储所有分块
        current_chunk = []    # 当前正在构建的块
        current_tokens = 0    # 当前块的 token 数

        # 当前列表至少有 3 个描述
        # 复用上面计算的每个描述的 token 数，避免重复编码
        for i, (desc, desc_tokens) in enumerate(
            zip(current_list, desc_token_counts), start=1
        ):
            # 定期让出事件循环
            await _cooperative_yield(i, every=32)

            # 如果添加当前描述会超出限制，完成当前块
            if current_tokens + desc_tokens > summary_context_size and current_chunk:
                # 确保块中至少有 2 个描述（尽可能）
                if len(current_chunk) == 1:
                    # 强制添加一个描述，确保每块至少 2 个
                    current_chunk.append(desc)
                    chunks.append(current_chunk)
                    logger.warning(
                        f"Summarizing {entity_or_relation_name}: Oversize description found"
                    )
                    current_chunk = []  # 下一组为空
                    current_tokens = 0
                else:  # 当前块已准备好进行摘要
                    chunks.append(current_chunk)
                    current_chunk = [desc]  # 留给下一组
                    current_tokens = desc_tokens
            else:
                current_chunk.append(desc)
                current_tokens += desc_tokens

        # 添加最后一个块（如果存在）
        if current_chunk:
            chunks.append(current_chunk)

        logger.info(
            f"   Summarizing {entity_or_relation_name}: Map {len(current_list)} descriptions into {len(chunks)} groups"
        )

        # Reduce 阶段：对每个块进行摘要
        new_summaries = []
        for i, chunk in enumerate(chunks, start=1):
            if len(chunk) == 1:
                # 优化：单个描述的块不需要 LLM 摘要
                new_summaries.append(chunk[0])
            else:
                # 多个描述需要 LLM 摘要
                summary = await _summarize_descriptions(
                    description_type,
                    entity_or_relation_name,
                    chunk,
                    global_config,
                    llm_response_cache,
                )
                new_summaries.append(summary)
                llm_was_used = True  # 标记在 Reduce 阶段使用了 LLM

        # 用新摘要更新当前列表，进行下一次迭代
        current_list = new_summaries


async def _summarize_descriptions(
    description_type: str,
    description_name: str,
    description_list: list[str],
    global_config: dict,
    llm_response_cache: BaseKVStorage | None = None,
) -> str:
    """使用 LLM 摘要描述列表的辅助函数

    【工作原理】
    1. 将描述列表转换为 JSONL 格式
    2. 按 token 限制截断
    3. 填充提示词模板
    4. 调用 LLM 生成摘要

    参数:
        description_type: 描述类型（"entity" 或 "relation"）
        description_name: 实体或关系名称
        description_list: 要摘要的描述列表
        global_config: 全局配置（包含 LLM 函数和设置）
        llm_response_cache: 可选的 LLM 响应缓存

    返回:
        str: 摘要后的描述字符串
    """
    # 获取提取角色的 LLM 函数
    use_llm_func: callable = global_config["role_llm_funcs"]["extract"]
    # 应用较高优先级（8）用于实体/关系摘要任务
    use_llm_func = partial(use_llm_func, _priority=DEFAULT_SUMMARY_PRIORITY)

    # 获取摘要语言配置
    addon_params = global_config.get("addon_params") or {}
    language = global_config.get("_resolved_summary_language")
    if language is None:
        language = addon_params.get("language", DEFAULT_SUMMARY_LANGUAGE)

    # 获取推荐的摘要长度
    summary_length_recommended = global_config["summary_length_recommended"]

    # 获取摘要提示词模板
    prompt_template = PROMPTS["summarize_entity_descriptions"]

    # 将描述转换为 JSONL 格式并应用基于 token 的截断
    tokenizer = global_config["tokenizer"]
    summary_context_size = global_config["summary_context_size"]

    # 创建包含 "Description" 字段的 JSON 对象列表
    json_descriptions = [{"Description": desc} for desc in description_list]

    # 使用 truncate_list_by_token_size 进行长度截断
    truncated_json_descriptions = truncate_list_by_token_size(
        json_descriptions,
        key=lambda x: json.dumps(x, ensure_ascii=False),
        max_token_size=summary_context_size,
        tokenizer=tokenizer,
    )

    # 转换为 JSONL 格式（每行一个 JSON 对象）
    joined_descriptions = "\n".join(
        json.dumps(desc, ensure_ascii=False) for desc in truncated_json_descriptions
    )

    # 准备提示词上下文
    context_base = dict(
        description_type=description_type,      # 描述类型
        description_name=description_name,      # 实体/关系名称
        description_list=joined_descriptions,   # 描述列表（JSONL）
        summary_length=summary_length_recommended,  # 推荐摘要长度
        language=language,                      # 摘要语言
    )
    # 填充提示词模板
    use_prompt = prompt_template.format(**context_base)

    # 使用带缓存的 LLM 函数（摘要生成使用较高优先级）
    summary, _ = await use_llm_func_with_cache(
        use_prompt,
        use_llm_func,
        llm_response_cache=llm_response_cache,
        cache_type="summary",
        llm_cache_identity=get_llm_cache_identity(global_config, "extract"),
    )

    # 清理摘要文本（移除可能导致 XML 序列化错误的控制字符）
    summary = sanitize_text_for_encoding(summary)

    # 检查摘要 token 长度是否超过嵌入限制
    embedding_token_limit = global_config.get("embedding_token_limit")
    if embedding_token_limit is not None and summary:
        tokenizer = global_config["tokenizer"]
        summary_token_count = len(tokenizer.encode(summary))
        threshold = int(embedding_token_limit)

        if summary_token_count > threshold:
            logger.warning(
                f"Summary tokens({summary_token_count}) exceeds embedding_token_limit({embedding_token_limit}) "
                f" for {description_type}: {description_name}"
            )

    return summary


def _handle_single_entity_extraction(
    record_attributes: list[str],
    chunk_key: str,
    timestamp: int,
    file_path: str = "unknown_source",
):
    """解析 LLM 输出的单个实体记录

    【作用】
    LLM 提取出的实体是一行文本，用分隔符切开后得到一个字段列表：
        ["entity", "实体名", "实体类型", "实体描述"]
    这个函数负责校验这些字段，并构造成结构化的实体字典。

    【参数说明】
    - record_attributes: 用分隔符切分后的字段列表
    - chunk_key: 来源文本块的唯一标识
    - timestamp: 时间戳（记录提取时间）
    - file_path: 来源文件路径

    【返回】
    - 成功: 实体字典 {entity_name, entity_type, description, source_id, ...}
    - 失败: None（字段数量不对、名称为空、类型不合法等）
    """
    # 校验：实体记录必须恰好有 4 个字段，且第一个字段包含 "entity"
    if len(record_attributes) != 4 or "entity" not in record_attributes[0]:
        # 字段数不对但确实是实体行（LLM 输出格式错误），记录警告
        if len(record_attributes) > 1 and "entity" in record_attributes[0]:
            logger.warning(
                f"{chunk_key}: LLM output format error; found {len(record_attributes)}/4 fields on ENTITY `{record_attributes[1]}` @ `{record_attributes[2] if len(record_attributes) > 2 else 'N/A'}`"
            )
            logger.debug(record_attributes)
        return None  # 格式不对，丢弃这条记录

    try:
        # 清理并规范化实体名称（去除多余引号等）
        entity_name = sanitize_and_normalize_extracted_text(
            record_attributes[1], remove_inner_quotes=True
        )

        # 清理后验证实体名称是否为空
        if not entity_name or not entity_name.strip():
            logger.info(
                f"Empty entity name found after sanitization. Original: '{record_attributes[1]}'"
            )
            return None

        # 用同样的清理流程处理实体类型
        entity_type = sanitize_and_normalize_extracted_text(
            record_attributes[2], remove_inner_quotes=True
        )

        # 验证类型：不能为空，不能包含特殊字符（防止注入和格式错误）
        if not entity_type.strip() or any(
            char in entity_type for char in ["'", "(", ")", "<", ">", "|", "/", "\\"]
        ):
            logger.warning(
                f"Entity extraction error: invalid entity type in: {record_attributes}"
            )
            return None

        # 处理逗号分隔的多个类型：取第一个非空值
        # （LLM 有时会输出 "Person, Organization" 这样的多类型）
        if "," in entity_type:
            original = entity_type
            tokens = [t.strip() for t in entity_type.split(",")]  # 按逗号切分并去空白
            non_empty = [t for t in tokens if t]  # 过滤空字符串
            if not non_empty:
                logger.warning(
                    f"Entity extraction error: all tokens empty after comma-split: '{original}'"
                )
                return None
            entity_type = non_empty[0]  # 取第一个非空类型
            logger.warning(
                f"Entity type contains comma, taking first non-empty token: '{original}' -> '{entity_type}'"
            )

        # 去除空格并转为小写（统一格式，便于后续去重和匹配）
        entity_type = entity_type.replace(" ", "").lower()

        # 用同样的清理流程处理实体描述
        entity_description = sanitize_and_normalize_extracted_text(record_attributes[3])

        # 描述不能为空
        if not entity_description.strip():
            logger.warning(
                f"Entity extraction error: empty description for entity '{entity_name}' of type '{entity_type}'"
            )
            return None

        # 所有校验通过，构造实体字典并返回
        return dict(
            entity_name=entity_name,
            entity_type=entity_type,
            description=entity_description,
            source_id=chunk_key,       # 来源文本块 ID
            file_path=file_path,       # 来源文件
            timestamp=timestamp,       # 提取时间
        )

    except ValueError as e:
        # 编码问题导致的错误
        logger.error(
            f"Entity extraction failed due to encoding issues in chunk {chunk_key}: {e}"
        )
        return None
    except Exception as e:
        # 其他未预期的错误
        logger.error(
            f"Entity extraction failed with unexpected error in chunk {chunk_key}: {e}"
        )
        return None


def _handle_single_relationship_extraction(
    record_attributes: list[str],
    chunk_key: str,
    timestamp: int,
    file_path: str = "unknown_source",
):
    """解析 LLM 输出的单个关系记录

    【作用】
    LLM 提取出的关系是一行文本，用分隔符切开后得到 5 个字段：
        ["relation", "源实体", "目标实体", "关系关键词", "关系描述"]
    这个函数负责校验这些字段，并构造成结构化的关系字典。

    【与实体解析的对比】
    - 实体记录: 4 个字段（entity + 名 + 类型 + 描述）
    - 关系记录: 5 个字段（relation + 源 + 目标 + 关键词 + 描述）

    【返回】
    - 成功: 关系字典 {src_id, tgt_id, weight, description, keywords, ...}
    - 失败: None（字段不对、源/目标为空、源==目标等）
    """
    # 校验：关系记录必须恰好有 5 个字段，且第一个字段包含 "relation"
    # （"relationship" 和 "relation" 视为等价，都包含 "relation" 子串）
    if (
        len(record_attributes) != 5 or "relation" not in record_attributes[0]
    ):  # treat "relationship" and "relation" interchangeable
        # 字段数不对但确实是关系行（LLM 输出格式错误），记录警告
        if len(record_attributes) > 1 and "relation" in record_attributes[0]:
            logger.warning(
                f"{chunk_key}: LLM output format error; found {len(record_attributes)}/5 fields on RELATION `{record_attributes[1]}`~`{record_attributes[2] if len(record_attributes) > 2 else 'N/A'}`"
            )
            logger.debug(record_attributes)
        return None  # 格式不对，丢弃

    try:
        # 清理并规范化源实体名称
        source = sanitize_and_normalize_extracted_text(
            record_attributes[1], remove_inner_quotes=True
        )
        # 清理并规范化目标实体名称
        target = sanitize_and_normalize_extracted_text(
            record_attributes[2], remove_inner_quotes=True
        )

        # 清理后验证源实体名称是否为空
        if not source:
            logger.info(
                f"Empty source entity found after sanitization. Original: '{record_attributes[1]}'"
            )
            return None

        # 验证目标实体名称是否为空
        if not target:
            logger.info(
                f"Empty target entity found after sanitization. Original: '{record_attributes[2]}'"
            )
            return None

        # 源和目标不能是同一个实体（自己跟自己没有关系）
        if source == target:
            logger.debug(
                f"Relationship source and target are the same in: {record_attributes}"
            )
            return None

        # 用同样的清理流程处理关系关键词
        edge_keywords = sanitize_and_normalize_extracted_text(
            record_attributes[3], remove_inner_quotes=True
        )
        # 将中文逗号统一替换为英文逗号（LLM 输出中文时可能用中文逗号）
        edge_keywords = edge_keywords.replace("，", ",")

        # 用同样的清理流程处理关系描述
        edge_description = sanitize_and_normalize_extracted_text(record_attributes[4])
        if not edge_description.strip():
            # 描述为空，丢弃
            logger.warning(
                f"Relationship extraction error: empty description for relation '{source}'~'{target}' in chunk '{chunk_key}'"
            )
            return None

        edge_source_id = chunk_key  # 来源文本块 ID
        # 尝试从最后一个字段解析权重（weight）：
        # 如果是浮点数则转换为 float，否则默认为 1.0
        weight = (
            float(record_attributes[-1].strip('"').strip("'"))
            if is_float_regex(record_attributes[-1].strip('"').strip("'"))
            else 1.0
        )

        # 所有校验通过，构造关系字典并返回
        return dict(
            src_id=source,             # 源实体名
            tgt_id=target,             # 目标实体名
            weight=weight,             # 关系权重（重要程度）
            description=edge_description,  # 关系描述
            keywords=edge_keywords,    # 关系关键词
            source_id=edge_source_id,  # 来源文本块 ID
            file_path=file_path,       # 来源文件
            timestamp=timestamp,       # 提取时间
        )

    except ValueError as e:
        # 编码问题导致的错误
        logger.warning(
            f"Relationship extraction failed due to encoding issues in chunk {chunk_key}: {e}"
        )
        return None
    except Exception as e:
        # 其他未预期的错误
        logger.warning(
            f"Relationship extraction failed with unexpected error in chunk {chunk_key}: {e}"
        )
        return None


def _normalize_text_extraction_record_attributes(
    record_attributes: list[str], chunk_key: str
) -> list[str]:
    """修复 LLM 输出中"关系行误用实体前缀"的常见错误

    【作用】
    LLM 有时会犯错：明明是关系记录（5 个字段），
    却在开头写了 "entity" 而不是 "relation"。
    这个函数检测到这种情况后，把前缀改回 "relation"。

    【判断逻辑】
    - 只有恰好 5 个字段（关系的特征）
    - 且第一个字段包含 "entity" 但不包含 "relation"
    才认为是"误用前缀"，需要修复。
    """
    if len(record_attributes) != 5:
        # 不是 5 个字段，不是关系行，原样返回
        return record_attributes

    prefix = record_attributes[0].strip().lower()  # 取前缀并转小写
    if "entity" not in prefix or "relation" in prefix:
        # 前缀不含 entity，或者已经含 relation，无需修复
        return record_attributes

    # 检测到误用前缀的关系行，记录警告并修复
    logger.warning(
        "Recovering mis-prefixed relation: `%s` ~ `%s`",
        record_attributes[1],
        record_attributes[2],
    )
    normalized = list(record_attributes)
    normalized[0] = "relation"
    return normalized


def _looks_like_json_extraction_result(result: str) -> bool:
    """判断 LLM 输出是否为 JSON 格式的提取结果

    【作用】
    LightRAG 支持两种提取输出（元组格式和 JSON 格式）。
    这个函数通过检查输出开头来判断是不是 JSON：
    - 以 { 或 [ 开头 → 是 JSON
    - 以 ``` 开头（markdown 代码围栏）→ 去掉围栏后再判断

    参数:
        result: LLM 的输出文本

    返回:
        bool: 是 JSON 格式返回 True，否则 False
    """
    stripped = result.strip()  # 去除首尾空白
    if not stripped:
        return False  # 空字符串不是 JSON

    if stripped.startswith(("{", "[")):
        return True  # 以 { 或 [ 开头，是 JSON

    if stripped.startswith("```"):
        # 以 markdown 代码围栏开头，去掉围栏后再判断
        return _strip_markdown_code_fence(stripped).strip().startswith(("{", "["))

    return False  # 其他情况不是 JSON


async def _process_json_extraction_result(
    result: str,
    chunk_key: str,
    timestamp: int,
    file_path: str = "unknown_source",
) -> tuple[dict, dict]:
    """处理 JSON 格式的实体提取结果

    【作用】
    当使用 JSON 提取模式时，LLM 返回的是一个 JSON 对象：
        {"entities": [...], "relationships": [...]}
    这个函数负责解析这个 JSON，提取出实体和关系。

    【为什么要用 json_repair？】
    较弱的 LLM 模型有时会输出格式不完全正确的 JSON
    （如缺少逗号、引号不匹配等）。
    json_repair 库能自动修复这些小错误，提高解析成功率。

    参数:
        result: LLM 返回的 JSON 文本
        chunk_key: 来源文本块标识
        timestamp: 时间戳
        file_path: 来源文件路径

    返回:
        tuple: (nodes_dict, edges_dict)
            - nodes_dict: {实体名: [实体数据列表]}
            - edges_dict: {(源,目标): [关系数据列表]}
    """
    # defaultdict(list): 访问不存在的键时自动创建空列表
    maybe_nodes = defaultdict(list)  # 收集实体
    maybe_edges = defaultdict(list)  # 收集关系

    try:
        # 用 json_repair 解析 JSON（先去掉 markdown 围栏）
        parsed = json_repair.loads(_strip_markdown_code_fence(result).strip())
    except Exception as e:
        # 解析失败，返回空结果
        logger.warning(f"{chunk_key}: Failed to parse JSON extraction result: {e}")
        return dict(maybe_nodes), dict(maybe_edges)

    if not isinstance(parsed, dict):
        # 解析结果不是字典（可能是列表或其他），返回空结果
        logger.warning(
            f"{chunk_key}: JSON extraction result is not a dict, got {type(parsed).__name__}"
        )
        return dict(maybe_nodes), dict(maybe_edges)

    # 修复 LaTeX 转义问题：
    # 模型在描述中引用 LaTeX 时常少写反斜杠（如 "\frac" 在 JSON 中是非法的），
    # 这个函数修复这些转义错误，避免公式被破坏。
    parsed = repair_vlm_json_escape_damage_nested(parsed, context=chunk_key)

    # --- 处理实体列表 ---
    entities_list = parsed.get("entities", [])  # 获取 entities 数组
    if not isinstance(entities_list, list):
        # entities 字段不是列表，记录警告并置为空
        logger.warning(
            f"{chunk_key}: 'entities' field is not a list in JSON extraction result"
        )
        entities_list = []

    # 遍历每个实体对象
    for entity_data in entities_list:
        if not isinstance(entity_data, dict):
            continue  # 跳过不是字典的元素

        try:
            # 清理并规范化实体名称
            entity_name = sanitize_and_normalize_extracted_text(
                str(entity_data.get("name", "")), remove_inner_quotes=True
            )
            if not entity_name or not entity_name.strip():
                # 名称为空，跳过
                logger.info(
                    f"{chunk_key}: Empty entity name found after sanitization in JSON result"
                )
                continue

            # 清理并规范化实体类型
            entity_type = sanitize_and_normalize_extracted_text(
                str(entity_data.get("type", "")), remove_inner_quotes=True
            )
            # 验证类型：不能为空，不能含特殊字符
            if not entity_type.strip() or any(
                char in entity_type
                for char in ["'", "(", ")", "<", ">", "|", "/", "\\"]
            ):
                logger.warning(
                    f"{chunk_key}: Invalid entity type '{entity_type}' for entity '{entity_name}'"
                )
                continue

            # 去空格、转小写（统一格式）
            entity_type = entity_type.replace(" ", "").lower()

            # 清理并规范化实体描述
            entity_description = sanitize_and_normalize_extracted_text(
                str(entity_data.get("description", ""))
            )
            if not entity_description.strip():
                # 描述为空，跳过
                logger.warning(
                    f"{chunk_key}: Empty description for entity '{entity_name}'"
                )
                continue

            # 截断过长的实体名（防止异常输入）
            truncated_name = _truncate_entity_identifier(
                entity_name,
                DEFAULT_ENTITY_NAME_MAX_LENGTH,
                chunk_key,
                "Entity name",
            )

            # 构造实体数据字典
            node_data = dict(
                entity_name=truncated_name,
                entity_type=entity_type,
                description=entity_description,
                source_id=chunk_key,
                file_path=file_path,
                timestamp=timestamp,
            )
            # 以实体名为键收集（同名实体会被收集到同一列表，后续合并）
            maybe_nodes[truncated_name].append(node_data)

        except Exception as e:
            # 处理单个实体出错，记录警告并继续处理下一个
            logger.warning(
                f"{chunk_key}: Failed to process entity from JSON result: {e}"
            )
            continue

    # --- 处理关系列表 ---
    relationships_list = parsed.get("relationships", [])  # 获取 relationships 数组
    if not isinstance(relationships_list, list):
        # relationships 字段不是列表，记录警告
        logger.warning(
            f"{chunk_key}: 'relationships' field is not a list in JSON extraction result"
        )
        relationships_list = []

    # 遍历每个关系对象
    for rel_data in relationships_list:
        if not isinstance(rel_data, dict):
            continue  # 跳过不是字典的元素

        try:
            # 清理并规范化源实体名称
            source = sanitize_and_normalize_extracted_text(
                str(rel_data.get("source", "")), remove_inner_quotes=True
            )
            # 清理并规范化目标实体名称
            target = sanitize_and_normalize_extracted_text(
                str(rel_data.get("target", "")), remove_inner_quotes=True
            )

            if not source:
                # 源实体为空，跳过
                logger.info(
                    f"{chunk_key}: Empty source entity in JSON relationship result"
                )
                continue
            if not target:
                # 目标实体为空，跳过
                logger.info(
                    f"{chunk_key}: Empty target entity in JSON relationship result"
                )
                continue
            if source == target:
                # 源和目标相同，跳过（自己不能跟自己有关系）
                logger.debug(f"{chunk_key}: Source and target are the same: '{source}'")
                continue

            # 清理并规范化关系关键词
            edge_keywords = sanitize_and_normalize_extracted_text(
                str(rel_data.get("keywords", "")), remove_inner_quotes=True
            )
            # 中文逗号统一为英文逗号
            edge_keywords = edge_keywords.replace("，", ",")

            # 清理并规范化关系描述
            edge_description = sanitize_and_normalize_extracted_text(
                str(rel_data.get("description", ""))
            )

            if not edge_description.strip():
                # 描述为空，跳过
                logger.warning(
                    f"{chunk_key}: Empty description for relationship '{source}' ~ '{target}', skipping"
                )
                continue

            # 截断过长的源实体名
            truncated_source = _truncate_entity_identifier(
                source,
                DEFAULT_ENTITY_NAME_MAX_LENGTH,
                chunk_key,
                "Relation entity",
            )
            # 截断过长的目标实体名
            truncated_target = _truncate_entity_identifier(
                target,
                DEFAULT_ENTITY_NAME_MAX_LENGTH,
                chunk_key,
                "Relation entity",
            )

            # 构造关系数据字典
            edge_data = dict(
                src_id=truncated_source,      # 源实体
                tgt_id=truncated_target,      # 目标实体
                weight=1.0,                   # 默认权重 1.0
                description=edge_description, # 关系描述
                keywords=edge_keywords,       # 关系关键词
                source_id=chunk_key,          # 来源文本块
                file_path=file_path,          # 来源文件
                timestamp=timestamp,          # 提取时间
            )
            # 以 (源,目标) 元组为键收集（相同关系会被收集到同一列表，后续合并）
            maybe_edges[(truncated_source, truncated_target)].append(edge_data)

        except Exception as e:
            # 处理单个关系出错，记录警告并继续处理下一个
            logger.warning(
                f"{chunk_key}: Failed to process relationship from JSON result: {e}"
            )
            continue

    # 将 defaultdict 转为普通 dict 后返回
    return dict(maybe_nodes), dict(maybe_edges)


# 异步函数：基于已有的 LLM 提取缓存数据重建实体和关系描述，避免重复调用 LLM
# entities_to_rebuild: 字典类型，映射实体名到需要重建的 chunk_id 列表。
# relationships_to_rebuild: 字典类型，映射关系元组 (src, tgt) 到需要重建的 chunk_id 列表。
# knowledge_graph_inst: 底层图谱存储实例。
# entities_vdb: 实体向量数据库存储实例。
# relationships_vdb: 关系向量数据库存储实例。
# text_chunks_storage: 文本块 kv 存储库。
# llm_response_cache: 缓存 LLM 响应的数据库。
# global_config: 全局配置字典。
# pipeline_status: 可选的管道状态对象。
# pipeline_status_lock: 异步锁，防止状态更新时的并发竞争。
# entity_chunks_storage: KV存储，保存每个实体对应的所有分块ID。
# relation_chunks_storage: KV存储，保存每个关系对应的所有分块ID。
async def rebuild_knowledge_from_chunks(
    entities_to_rebuild: dict[str, list[str]],
    relationships_to_rebuild: dict[tuple[str, str], list[str]],
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    text_chunks_storage: BaseKVStorage,
    llm_response_cache: BaseKVStorage,
    global_config: dict[str, str],
    pipeline_status: dict | None = None,
    pipeline_status_lock=None,
    entity_chunks_storage: BaseKVStorage | None = None,
    relation_chunks_storage: BaseKVStorage | None = None,
) -> None:
    # 如果实体和关系均不需要重建，直接返回，不进行多余运算。
    if not entities_to_rebuild and not relationships_to_rebuild:
        return

    # 使用 set() 集合合并所有涉及的文本块 ID，去重。
    all_referenced_chunk_ids = set()
    for chunk_ids in entities_to_rebuild.values():
        all_referenced_chunk_ids.update(chunk_ids)
    for chunk_ids in relationships_to_rebuild.values():
        all_referenced_chunk_ids.update(chunk_ids)

    # 构造日志信息，打印待重建的文本块数量。
    status_message = f"Rebuilding knowledge from {len(all_referenced_chunk_ids)} cached chunk extractions (parallel processing)"
    logger.info(status_message)
    # 如果有管道状态和锁，安全地将消息写入状态。
    if pipeline_status is not None and pipeline_status_lock is not None:
        async with pipeline_status_lock:
            pipeline_status["latest_message"] = status_message
            pipeline_status["history_messages"].append(status_message)

    # 从 LLM 缓存数据库中，批量获取这些文本分块对应的历史提取结果（包括抽取出的实体和关系文本）。
    cached_results = await _get_cached_extraction_results(
        llm_response_cache,
        all_referenced_chunk_ids,
        text_chunks_storage=text_chunks_storage,
    )

    # 如果没有任何缓存抽取结果，提示警告并退出。
    if not cached_results:
        status_message = "No cached extraction results found, cannot rebuild"
        logger.warning(status_message)
        if pipeline_status is not None and pipeline_status_lock is not None:
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = status_message
                pipeline_status["history_messages"].append(status_message)
        return

    # 解析缓存的提取内容。
    chunk_entities = {}  # 存放分块到实体的映射，格式：chunk_id -> {entity_name: [entity_data]}
    chunk_relationships = {}  # 存放分块到关系的映射，格式：chunk_id -> {(src, tgt): [relationship_data]}

    # 循环遍历每一个分块对应的缓存结果。
    for chunk_id, results in cached_results.items():
        try:
            # defaultdict(list) 可以防止 Key 不存在时抛出 KeyError 异常，默认返回空列表 []。
            chunk_entities[chunk_id] = defaultdict(list)
            chunk_relationships[chunk_id] = defaultdict(list)

            # 一个分块可能经历过多次提取，遍历这批提取记录。
            for result in results:
                # 重新从字符串/文本格式中解析并构建实体与关系记录。
                entities, relationships = await _rebuild_from_extraction_result(
                    text_chunks_storage=text_chunks_storage,
                    chunk_id=chunk_id,
                    extraction_result=result[0], # 缓存的 LLM 提取输出内容。
                    timestamp=result[1],         # 缓存的时间戳。
                )

                # 将本次解析出来的实体合并到 chunk_entities 中。
                for entity_name, entity_list in entities.items():
                    if entity_name not in chunk_entities[chunk_id]:
                        chunk_entities[chunk_id][entity_name].extend(entity_list)
                    elif len(chunk_entities[chunk_id][entity_name]) == 0:
                        chunk_entities[chunk_id][entity_name].extend(entity_list)
                    else:
                        # 如果出现同名实体，对比描述（description）字符串长度，保留描述更为详尽（字数更多）的版本。
                        existing_desc_len = len(
                            chunk_entities[chunk_id][entity_name][0].get(
                                "description", ""
                            )
                            or ""
                        )
                        new_desc_len = len(entity_list[0].get("description", "") or "")

                        if new_desc_len > existing_desc_len:
                            chunk_entities[chunk_id][entity_name] = list(entity_list)

                # 同样地，将关系合并到 chunk_relationships 并进行描述长度去重保留。
                for rel_key, rel_list in relationships.items():
                    if rel_key not in chunk_relationships[chunk_id]:
                        chunk_relationships[chunk_id][rel_key].extend(rel_list)
                    elif len(chunk_relationships[chunk_id][rel_key]) == 0:
                        chunk_relationships[chunk_id][rel_key].extend(rel_list)
                    else:
                        existing_desc_len = len(
                            chunk_relationships[chunk_id][rel_key][0].get(
                                "description", ""
                            )
                            or ""
                        )
                        new_desc_len = len(rel_list[0].get("description", "") or "")

                        if new_desc_len > existing_desc_len:
                            chunk_relationships[chunk_id][rel_key] = list(rel_list)

        except Exception as e:
            # 捕获解析单条缓存时的报错，记录日志并继续处理其他分块，提升代码鲁棒性。
            status_message = (
                f"Failed to parse cached extraction result for chunk {chunk_id}: {e}"
            )
            logger.info(status_message)
            if pipeline_status is not None and pipeline_status_lock is not None:
                async with pipeline_status_lock:
                    pipeline_status["latest_message"] = status_message
                    pipeline_status["history_messages"].append(status_message)
            continue

    # 信号量控制并发限额。
    # llm_model_max_async 控制最大并发连接。这里图谱重建不涉及 LLM 调用，主要是本地 I/O，故放大至 2 倍。
    graph_max_async = global_config.get("llm_model_max_async", 4) * 2
    # 【什么是信号量 (Semaphore)？】
    # 信号量是一种限制并发任务数的同步机制。初始值为限制数。
    # 协程使用 async with semaphore 获取许可（值减1），执行完释放（值加1）。当值为0时，后续进入的协程会排队等待。
    semaphore = asyncio.Semaphore(graph_max_async)

    # 计数器，记录成功和失败的任务数。
    rebuilt_entities_count = 0
    rebuilt_relationships_count = 0
    failed_entities_count = 0
    failed_relationships_count = 0

    # 内部异步函数：带锁重建单个实体。
    async def _locked_rebuild_entity(entity_name, chunk_ids):
        # nonlocal: 声明修改外部嵌套函数作用域内的局部变量，而不是创建新变量。
        nonlocal rebuilt_entities_count, failed_entities_count
        # 获取并发信号量许可。
        async with semaphore:
            workspace = global_config.get("workspace", "")
            namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"
            # 针对正在写入的实体名称加排他锁，防止跟其他写入协程产生冲突。
            async with get_storage_keyed_lock(
                [entity_name], namespace=namespace, enable_logging=False
            ):
                try:
                    # 调用具体重建逻辑。
                    await _rebuild_single_entity(
                        knowledge_graph_inst=knowledge_graph_inst,
                        entities_vdb=entities_vdb,
                        entity_name=entity_name,
                        chunk_ids=chunk_ids,
                        chunk_entities=chunk_entities,
                        llm_response_cache=llm_response_cache,
                        global_config=global_config,
                        entity_chunks_storage=entity_chunks_storage,
                    )
                    rebuilt_entities_count += 1
                except Exception as e:
                    failed_entities_count += 1
                    status_message = f"Failed to rebuild `{entity_name}`: {e}"
                    logger.info(status_message)
                    if pipeline_status is not None and pipeline_status_lock is not None:
                        async with pipeline_status_lock:
                            pipeline_status["latest_message"] = status_message
                            pipeline_status["history_messages"].append(status_message)

    # 内部异步函数：带锁重建单个关系。
    async def _locked_rebuild_relationship(src, tgt, chunk_ids):
        nonlocal rebuilt_relationships_count, failed_relationships_count
        async with semaphore:
            workspace = global_config.get("workspace", "")
            namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"
            # 对关系两端顶点进行排序，并对 sorted 后的边加排他锁，防止死锁。
            sorted_key_parts = sorted([src, tgt])
            async with get_storage_keyed_lock(
                sorted_key_parts,
                namespace=namespace,
                enable_logging=False,
            ):
                try:
                    await _rebuild_single_relationship(
                        knowledge_graph_inst=knowledge_graph_inst,
                        relationships_vdb=relationships_vdb,
                        entities_vdb=entities_vdb,
                        src=src,
                        tgt=tgt,
                        chunk_ids=chunk_ids,
                        chunk_relationships=chunk_relationships,
                        llm_response_cache=llm_response_cache,
                        global_config=global_config,
                        relation_chunks_storage=relation_chunks_storage,
                        entity_chunks_storage=entity_chunks_storage,
                        pipeline_status=pipeline_status,
                        pipeline_status_lock=pipeline_status_lock,
                    )
                    rebuilt_relationships_count += 1
                except Exception as e:
                    failed_relationships_count += 1
                    status_message = f"Failed to rebuild `{src}`~`{tgt}`: {e}"
                    logger.info(status_message)
                    if pipeline_status is not None and pipeline_status_lock is not None:
                        async with pipeline_status_lock:
                            pipeline_status["latest_message"] = status_message
                            pipeline_status["history_messages"].append(status_message)

    # 创建空列表，用于收集所有的异步任务。
    tasks = []

    # 循环遍历 entities_to_rebuild，使用 asyncio.create_task 将任务放入事件循环后台并发调度。
    for entity_name, chunk_ids in entities_to_rebuild.items():
        task = asyncio.create_task(_locked_rebuild_entity(entity_name, chunk_ids))
        tasks.append(task)

    # 同样为所有的关系重建生成后台协程任务。
    for (src, tgt), chunk_ids in relationships_to_rebuild.items():
        task = asyncio.create_task(_locked_rebuild_relationship(src, tgt, chunk_ids))
        tasks.append(task)

    # 记录准备并发处理的任务数。
    status_message = f"Starting parallel rebuild of {len(entities_to_rebuild)} entities and {len(relationships_to_rebuild)} relationships (async: {graph_max_async})"
    logger.info(status_message)
    if pipeline_status is not None and pipeline_status_lock is not None:
        async with pipeline_status_lock:
            pipeline_status["latest_message"] = status_message
            pipeline_status["history_messages"].append(status_message)

    # asyncio.wait: 并发等待一系列任务执行完毕。
    # return_when=asyncio.FIRST_EXCEPTION: 只要有一个任务抛出了未处理的异常，就立即停止等待，返回当前状态。
    # done 集合包含已执行完的（包括出错的）任务，pending 集合包含还在运行中的任务。
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)

    first_exception = None

    # 检查已完成的任务中是否包含未捕获的严重异常。
    for task in done:
        try:
            # task.exception() 获取协程任务的报错。如果没有报错则返回 None。
            exception = task.exception()
            if exception is not None:
                if first_exception is None:
                    # 捕获第一个异常并记录。
                    first_exception = exception
            else:
                # 若无报错，调用 task.result() 获取任务返回值（本任务返回 None，仅做标示已完成）。
                task.result()
        except Exception as e:
            if first_exception is None:
                first_exception = e

    # 如果检测到子协程出现非预期崩溃，则终止所有其他正在运行的任务。
    if first_exception is not None:
        # 遍历挂起的任务列表，调用 cancel() 主动发送取消信号。
        for pending_task in pending:
            pending_task.cancel()

        # 等待 pending 任务全部取消退场。
        if pending:
            await asyncio.wait(pending)

        # 向上级调用者重新抛出捕获到的第一个异常。
        raise first_exception

    # 拼装最终的汇总报告信息。
    status_message = f"KG rebuild completed: {rebuilt_entities_count} entities and {rebuilt_relationships_count} relationships rebuilt successfully."
    if failed_entities_count > 0 or failed_relationships_count > 0:
        status_message += f" Failed: {failed_entities_count} entities, {failed_relationships_count} relationships."

    # 记录信息日志并更新管道状态。
    logger.info(status_message)
    if pipeline_status is not None and pipeline_status_lock is not None:
        async with pipeline_status_lock:
            pipeline_status["latest_message"] = status_message
            pipeline_status["history_messages"].append(status_message)


async def _get_cached_extraction_results(
    llm_response_cache: BaseKVStorage,
    chunk_ids: set[str],
    text_chunks_storage: BaseKVStorage,
) -> dict[str, list[str]]:
    """Get cached extraction results for specific chunk IDs

    This function retrieves cached LLM extraction results for the given chunk IDs and returns
    them sorted by creation time. The results are sorted at two levels:
    1. Individual extraction results within each chunk are sorted by create_time (earliest first)
    2. Chunks themselves are sorted by the create_time of their earliest extraction result

    Args:
        llm_response_cache: LLM response cache storage
        chunk_ids: Set of chunk IDs to get cached results for
        text_chunks_storage: Text chunks storage for retrieving chunk data and LLM cache references

    Returns:
        Dict mapping chunk_id -> list of extraction_result_text, where:
        - Keys (chunk_ids) are ordered by the create_time of their first extraction result
        - Values (extraction results) are ordered by create_time within each chunk
    """
    cached_results = {}

    # Collect all LLM cache IDs from chunks
    all_cache_ids = set()

    # Read from storage
    chunk_data_list = await text_chunks_storage.get_by_ids(list(chunk_ids))
    for chunk_data in chunk_data_list:
        if chunk_data and isinstance(chunk_data, dict):
            llm_cache_list = chunk_data.get("llm_cache_list", [])
            if llm_cache_list:
                all_cache_ids.update(llm_cache_list)
        else:
            logger.warning(f"Chunk data is invalid or None: {chunk_data}")

    if not all_cache_ids:
        logger.warning(f"No LLM cache IDs found for {len(chunk_ids)} chunk IDs")
        return cached_results

    # Batch get LLM cache entries
    cache_data_list = await llm_response_cache.get_by_ids(list(all_cache_ids))

    # Process cache entries and group by chunk_id
    valid_entries = 0
    for cache_entry in cache_data_list:
        if (
            cache_entry is not None
            and isinstance(cache_entry, dict)
            and cache_entry.get("cache_type") == "extract"
            and cache_entry.get("chunk_id") in chunk_ids
        ):
            chunk_id = cache_entry["chunk_id"]
            extraction_result = cache_entry["return"]
            create_time = cache_entry.get(
                "create_time", 0
            )  # Get creation time, default to 0
            valid_entries += 1

            # Support multiple LLM caches per chunk
            if chunk_id not in cached_results:
                cached_results[chunk_id] = []
            # Store tuple with extraction result and creation time for sorting
            cached_results[chunk_id].append((extraction_result, create_time))

    # Sort extraction results by create_time for each chunk and collect earliest times
    chunk_earliest_times = {}
    for chunk_id in cached_results:
        # Sort by create_time (x[1]), then extract only extraction_result (x[0])
        cached_results[chunk_id].sort(key=lambda x: x[1])
        # Store the earliest create_time for this chunk (first item after sorting)
        chunk_earliest_times[chunk_id] = cached_results[chunk_id][0][1]

    # Sort cached_results by the earliest create_time of each chunk
    sorted_chunk_ids = sorted(
        chunk_earliest_times.keys(), key=lambda chunk_id: chunk_earliest_times[chunk_id]
    )

    # Rebuild cached_results in sorted order
    sorted_cached_results = {}
    for chunk_id in sorted_chunk_ids:
        sorted_cached_results[chunk_id] = cached_results[chunk_id]

    logger.info(
        f"Found {valid_entries} valid cache entries, {len(sorted_cached_results)} chunks with results"
    )
    return sorted_cached_results  # each item: list(extraction_result, create_time)


async def _process_extraction_result(
    result: str,
    chunk_key: str,
    timestamp: int,
    file_path: str = "unknown_source",
    tuple_delimiter: str = "<|#|>",
    completion_delimiter: str = "<|COMPLETE|>",
) -> tuple[dict, dict]:
    """Process a single extraction result (either initial or gleaning)
    Args:
        result (str): The extraction result to process
        chunk_key (str): The chunk key for source tracking
        file_path (str): The file path for citation
        tuple_delimiter (str): Delimiter for tuple fields
        record_delimiter (str): Delimiter for records
        completion_delimiter (str): Delimiter for completion
    Returns:
        tuple: (nodes_dict, edges_dict) containing the extracted entities and relationships
    """
    maybe_nodes = defaultdict(list)
    maybe_edges = defaultdict(list)

    if completion_delimiter not in result:
        logger.warning(
            f"{chunk_key}: Complete delimiter can not be found in extraction result"
        )

    # Split LLL output result to records by "\n"
    records = split_string_by_multi_markers(
        result,
        ["\n", completion_delimiter, completion_delimiter.lower()],
    )

    # Fix LLM output format error which use tuple_delimiter to separate record instead of "\n"
    fixed_records = []
    for i, record in enumerate(records, start=1):
        record = record.strip()
        if record is None:
            continue
        entity_records = split_string_by_multi_markers(
            record, [f"{tuple_delimiter}entity{tuple_delimiter}"]
        )
        for entity_record in entity_records:
            if not entity_record.startswith("entity") and not entity_record.startswith(
                "relation"
            ):
                entity_record = f"entity<|{entity_record}"
            entity_relation_records = split_string_by_multi_markers(
                # treat "relationship" and "relation" interchangeable
                entity_record,
                [
                    f"{tuple_delimiter}relationship{tuple_delimiter}",
                    f"{tuple_delimiter}relation{tuple_delimiter}",
                ],
            )
            for entity_relation_record in entity_relation_records:
                if not entity_relation_record.startswith(
                    "entity"
                ) and not entity_relation_record.startswith("relation"):
                    entity_relation_record = (
                        f"relation{tuple_delimiter}{entity_relation_record}"
                    )
                fixed_records.append(entity_relation_record)
        await _cooperative_yield(i, every=8)

    if len(fixed_records) != len(records):
        logger.warning(
            f"{chunk_key}: LLM output format error; find LLM use {tuple_delimiter} as record separators instead new-line"
        )

    delimiter_core = tuple_delimiter[2:-2]  # Extract "#" from "<|#|>"
    delimiter_core_lower = delimiter_core.lower()
    for i, record in enumerate(fixed_records, start=1):
        record = record.strip()
        if record is None:
            continue

        # Fix various forms of tuple_delimiter corruption from the LLM output using the dedicated function
        record = fix_tuple_delimiter_corruption(record, delimiter_core, tuple_delimiter)
        if delimiter_core != delimiter_core_lower:
            # change delimiter_core to lower case, and fix again
            record = fix_tuple_delimiter_corruption(
                record, delimiter_core_lower, tuple_delimiter
            )

        record_attributes = split_string_by_multi_markers(record, [tuple_delimiter])
        record_attributes = _normalize_text_extraction_record_attributes(
            record_attributes, chunk_key
        )

        # Try to parse as entity
        entity_data = _handle_single_entity_extraction(
            record_attributes, chunk_key, timestamp, file_path
        )
        if entity_data is not None:
            truncated_name = _truncate_entity_identifier(
                entity_data["entity_name"],
                DEFAULT_ENTITY_NAME_MAX_LENGTH,
                chunk_key,
                "Entity name",
            )
            entity_data["entity_name"] = truncated_name
            maybe_nodes[truncated_name].append(entity_data)
            await _cooperative_yield(i, every=8)
            continue

        # Try to parse as relationship
        relationship_data = _handle_single_relationship_extraction(
            record_attributes, chunk_key, timestamp, file_path
        )
        if relationship_data is not None:
            truncated_source = _truncate_entity_identifier(
                relationship_data["src_id"],
                DEFAULT_ENTITY_NAME_MAX_LENGTH,
                chunk_key,
                "Relation entity",
            )
            truncated_target = _truncate_entity_identifier(
                relationship_data["tgt_id"],
                DEFAULT_ENTITY_NAME_MAX_LENGTH,
                chunk_key,
                "Relation entity",
            )
            relationship_data["src_id"] = truncated_source
            relationship_data["tgt_id"] = truncated_target
            maybe_edges[(truncated_source, truncated_target)].append(relationship_data)
        await _cooperative_yield(i, every=8)

    return dict(maybe_nodes), dict(maybe_edges)


async def _rebuild_from_extraction_result(
    text_chunks_storage: BaseKVStorage,
    extraction_result: str,
    chunk_id: str,
    timestamp: int,
) -> tuple[dict, dict]:
    """Parse cached extraction result using the same logic as extract_entities.

    Supports both JSON and delimiter-based formats for backward compatibility.
    Attempts JSON parsing first; if the cached result looks like JSON (starts with '{'),
    uses the JSON parser. Otherwise, falls back to the traditional delimiter-based parser.

    Args:
        text_chunks_storage: Text chunks storage to get chunk data
        extraction_result: The cached LLM extraction result
        chunk_id: The chunk ID for source tracking

    Returns:
        Tuple of (entities_dict, relationships_dict)
    """

    # Get chunk data for file_path from storage
    chunk_data = await text_chunks_storage.get_by_id(chunk_id)
    file_path = (
        chunk_data.get("file_path", "unknown_source")
        if chunk_data
        else "unknown_source"
    )

    # Auto-detect format: try JSON first if the result looks like JSON
    if _looks_like_json_extraction_result(extraction_result):
        # Likely JSON format (from entity_extraction_use_json mode)
        nodes, edges = await _process_json_extraction_result(
            extraction_result,
            chunk_id,
            timestamp,
            file_path,
        )
        # If JSON parsing yielded results, use them
        if nodes or edges:
            return nodes, edges
        # Otherwise fall through to text-based parsing

    # Fall back to traditional delimiter-based parsing
    return await _process_extraction_result(
        extraction_result,
        chunk_id,
        timestamp,
        file_path,
        tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
        completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
    )


async def _rebuild_single_entity(
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    entity_name: str,
    chunk_ids: list[str],
    chunk_entities: dict,
    llm_response_cache: BaseKVStorage,
    global_config: dict[str, str],
    entity_chunks_storage: BaseKVStorage | None = None,
    pipeline_status: dict | None = None,
    pipeline_status_lock=None,
) -> None:
    """Rebuild a single entity from cached extraction results"""

    # Get current entity data
    current_entity = await knowledge_graph_inst.get_node(entity_name)
    if not current_entity:
        return

    # Helper function to update entity in both graph and vector storage
    async def _update_entity_storage(
        final_description: str,
        entity_type: str,
        file_paths: list[str],
        source_chunk_ids: list[str],
        truncation_info: str = "",
    ):
        try:
            # Update entity in graph storage (critical path)
            updated_entity_data = {
                **current_entity,
                "description": final_description,
                "entity_type": entity_type,
                "source_id": GRAPH_FIELD_SEP.join(source_chunk_ids),
                "file_path": GRAPH_FIELD_SEP.join(file_paths)
                if file_paths
                else current_entity.get("file_path", "unknown_source"),
                "created_at": int(time.time()),
                "truncate": truncation_info,
            }
            await knowledge_graph_inst.upsert_node(entity_name, updated_entity_data)

            # Update entity in vector database (equally critical)
            entity_vdb_id = compute_mdhash_id(entity_name, prefix="ent-")
            entity_content = _truncate_vdb_content(
                f"{entity_name}\n{final_description}",
                global_config,
                f"entity:{entity_name}",
            )

            vdb_data = {
                entity_vdb_id: {
                    "content": entity_content,
                    "entity_name": entity_name,
                    "source_id": updated_entity_data["source_id"],
                    "description": final_description,
                    "entity_type": entity_type,
                    "file_path": updated_entity_data["file_path"],
                }
            }

            # Use safe operation wrapper - VDB failure must throw exception
            await safe_vdb_operation_with_exception(
                operation=lambda: entities_vdb.upsert(vdb_data),
                operation_name="rebuild_entity_upsert",
                entity_name=entity_name,
                max_retries=3,
                retry_delay=0.1,
            )

        except Exception as e:
            error_msg = f"Failed to update entity storage for `{entity_name}`: {e}"
            logger.error(error_msg)
            raise  # Re-raise exception

    # normalized_chunk_ids = merge_source_ids([], chunk_ids)
    normalized_chunk_ids = chunk_ids

    if entity_chunks_storage is not None and normalized_chunk_ids:
        await entity_chunks_storage.upsert(
            {
                entity_name: {
                    "chunk_ids": normalized_chunk_ids,
                    "count": len(normalized_chunk_ids),
                }
            }
        )

    limit_method = (
        global_config.get("source_ids_limit_method") or SOURCE_IDS_LIMIT_METHOD_KEEP
    )

    limited_chunk_ids = apply_source_ids_limit(
        normalized_chunk_ids,
        global_config["max_source_ids_per_entity"],
        limit_method,
        identifier=f"`{entity_name}`",
    )

    # Collect all entity data from relevant (limited) chunks
    all_entity_data = []
    for chunk_id in limited_chunk_ids:
        if chunk_id in chunk_entities and entity_name in chunk_entities[chunk_id]:
            all_entity_data.extend(chunk_entities[chunk_id][entity_name])

    if not all_entity_data:
        logger.warning(
            f"No entity data found for `{entity_name}`, trying to rebuild from relationships"
        )

        # Get all edges connected to this entity
        edges = await knowledge_graph_inst.get_node_edges(entity_name)
        if not edges:
            logger.warning(f"No relations attached to entity `{entity_name}`")
            return

        # Collect relationship data to extract entity information
        relationship_descriptions = []
        file_paths = set()

        # Get edge data for all connected relationships
        for src_id, tgt_id in edges:
            edge_data = await knowledge_graph_inst.get_edge(src_id, tgt_id)
            if edge_data:
                if edge_data.get("description"):
                    relationship_descriptions.append(edge_data["description"])

                if edge_data.get("file_path"):
                    edge_file_paths = edge_data["file_path"].split(GRAPH_FIELD_SEP)
                    file_paths.update(edge_file_paths)

        # deduplicate descriptions
        description_list = list(dict.fromkeys(relationship_descriptions))

        # Generate final description from relationships or fallback to current
        if description_list:
            final_description, _ = await _handle_entity_relation_summary(
                "Entity",
                entity_name,
                description_list,
                GRAPH_FIELD_SEP,
                global_config,
                llm_response_cache=llm_response_cache,
            )
        else:
            final_description = current_entity.get("description", "")

        entity_type = current_entity.get("entity_type", "UNKNOWN")
        await _update_entity_storage(
            final_description,
            entity_type,
            file_paths,
            limited_chunk_ids,
        )
        return

    # Process cached entity data
    descriptions = []
    entity_types = []
    file_paths_list = []
    seen_paths = set()

    for entity_data in all_entity_data:
        if entity_data.get("description"):
            descriptions.append(entity_data["description"])
        if entity_data.get("entity_type"):
            entity_types.append(entity_data["entity_type"])
        if entity_data.get("file_path"):
            file_path = entity_data["file_path"]
            if file_path and file_path not in seen_paths:
                file_paths_list.append(file_path)
                seen_paths.add(file_path)

    # Apply MAX_FILE_PATHS limit
    max_file_paths = global_config.get("max_file_paths", DEFAULT_MAX_FILE_PATHS)
    file_path_placeholder = global_config.get(
        "file_path_more_placeholder", DEFAULT_FILE_PATH_MORE_PLACEHOLDER
    )
    limit_method = global_config.get("source_ids_limit_method")

    original_count = len(file_paths_list)
    if original_count > max_file_paths:
        if limit_method == SOURCE_IDS_LIMIT_METHOD_FIFO:
            # FIFO: keep tail (newest), discard head
            file_paths_list = file_paths_list[-max_file_paths:]
        else:
            # KEEP: keep head (earliest), discard tail
            file_paths_list = file_paths_list[:max_file_paths]

        file_paths_list.append(
            f"...{file_path_placeholder}...({limit_method} {max_file_paths}/{original_count})"
        )
        logger.info(
            f"Limited `{entity_name}`: file_path {original_count} -> {max_file_paths} ({limit_method})"
        )

    # Remove duplicates while preserving order
    description_list = list(dict.fromkeys(descriptions))
    entity_types = list(dict.fromkeys(entity_types))

    # Get most common entity type
    entity_type = (
        max(set(entity_types), key=entity_types.count)
        if entity_types
        else current_entity.get("entity_type", "UNKNOWN")
    )

    # Generate final description from entities or fallback to current
    if description_list:
        final_description, _ = await _handle_entity_relation_summary(
            "Entity",
            entity_name,
            description_list,
            GRAPH_FIELD_SEP,
            global_config,
            llm_response_cache=llm_response_cache,
        )
    else:
        final_description = current_entity.get("description", "")

    if len(limited_chunk_ids) < len(normalized_chunk_ids):
        truncation_info = (
            f"{limit_method} {len(limited_chunk_ids)}/{len(normalized_chunk_ids)}"
        )
    else:
        truncation_info = ""

    await _update_entity_storage(
        final_description,
        entity_type,
        file_paths_list,
        limited_chunk_ids,
        truncation_info,
    )

    # Log rebuild completion with truncation info
    status_message = f"Rebuild `{entity_name}` from {len(chunk_ids)} chunks"
    if truncation_info:
        status_message += f" ({truncation_info})"
    logger.info(status_message)
    # Update pipeline status
    if pipeline_status is not None and pipeline_status_lock is not None:
        async with pipeline_status_lock:
            pipeline_status["latest_message"] = status_message
            pipeline_status["history_messages"].append(status_message)


async def _rebuild_single_relationship(
    knowledge_graph_inst: BaseGraphStorage,
    relationships_vdb: BaseVectorStorage,
    entities_vdb: BaseVectorStorage,
    src: str,
    tgt: str,
    chunk_ids: list[str],
    chunk_relationships: dict,
    llm_response_cache: BaseKVStorage,
    global_config: dict[str, str],
    relation_chunks_storage: BaseKVStorage | None = None,
    entity_chunks_storage: BaseKVStorage | None = None,
    pipeline_status: dict | None = None,
    pipeline_status_lock=None,
) -> None:
    """Rebuild a single relationship from cached extraction results

    Note: This function assumes the caller has already acquired the appropriate
    keyed lock for the relationship pair to ensure thread safety.
    """

    # Get current relationship data
    current_relationship = await knowledge_graph_inst.get_edge(src, tgt)
    if not current_relationship:
        return

    # normalized_chunk_ids = merge_source_ids([], chunk_ids)
    normalized_chunk_ids = chunk_ids

    if relation_chunks_storage is not None and normalized_chunk_ids:
        storage_key = make_relation_chunk_key(src, tgt)
        await relation_chunks_storage.upsert(
            {
                storage_key: {
                    "chunk_ids": normalized_chunk_ids,
                    "count": len(normalized_chunk_ids),
                }
            }
        )

    limit_method = (
        global_config.get("source_ids_limit_method") or SOURCE_IDS_LIMIT_METHOD_KEEP
    )
    limited_chunk_ids = apply_source_ids_limit(
        normalized_chunk_ids,
        global_config["max_source_ids_per_relation"],
        limit_method,
        identifier=f"`{src}`~`{tgt}`",
    )

    # Collect all relationship data from relevant chunks
    all_relationship_data = []
    for chunk_id in limited_chunk_ids:
        if chunk_id in chunk_relationships:
            # Check both (src, tgt) and (tgt, src) since relationships can be bidirectional
            for edge_key in [(src, tgt), (tgt, src)]:
                if edge_key in chunk_relationships[chunk_id]:
                    all_relationship_data.extend(
                        chunk_relationships[chunk_id][edge_key]
                    )

    if not all_relationship_data:
        logger.warning(f"No relation data found for `{src}-{tgt}`")
        return

    # Merge descriptions and keywords
    descriptions = []
    keywords = []
    weights = []
    file_paths_list = []
    seen_paths = set()

    for rel_data in all_relationship_data:
        if rel_data.get("description"):
            descriptions.append(rel_data["description"])
        if rel_data.get("keywords"):
            keywords.append(rel_data["keywords"])
        if rel_data.get("weight"):
            weights.append(rel_data["weight"])
        if rel_data.get("file_path"):
            file_path = rel_data["file_path"]
            if file_path and file_path not in seen_paths:
                file_paths_list.append(file_path)
                seen_paths.add(file_path)

    # Apply count limit
    max_file_paths = global_config.get("max_file_paths", DEFAULT_MAX_FILE_PATHS)
    file_path_placeholder = global_config.get(
        "file_path_more_placeholder", DEFAULT_FILE_PATH_MORE_PLACEHOLDER
    )
    limit_method = global_config.get("source_ids_limit_method")

    original_count = len(file_paths_list)
    if original_count > max_file_paths:
        if limit_method == SOURCE_IDS_LIMIT_METHOD_FIFO:
            # FIFO: keep tail (newest), discard head
            file_paths_list = file_paths_list[-max_file_paths:]
        else:
            # KEEP: keep head (earliest), discard tail
            file_paths_list = file_paths_list[:max_file_paths]

        file_paths_list.append(
            f"...{file_path_placeholder}...({limit_method} {max_file_paths}/{original_count})"
        )
        logger.info(
            f"Limited `{src}`~`{tgt}`: file_path {original_count} -> {max_file_paths} ({limit_method})"
        )

    # Remove duplicates while preserving order
    description_list = list(dict.fromkeys(descriptions))
    keywords = list(dict.fromkeys(keywords))

    combined_keywords = (
        ", ".join(set(keywords))
        if keywords
        else current_relationship.get("keywords", "")
    )

    weight = sum(weights) if weights else current_relationship.get("weight", 1.0)

    # Generate final description from relations or fallback to current
    if description_list:
        final_description, _ = await _handle_entity_relation_summary(
            "Relation",
            f"{src}-{tgt}",
            description_list,
            GRAPH_FIELD_SEP,
            global_config,
            llm_response_cache=llm_response_cache,
        )
    else:
        # fallback to keep current(unchanged)
        final_description = current_relationship.get("description", "")

    if len(limited_chunk_ids) < len(normalized_chunk_ids):
        truncation_info = (
            f"{limit_method} {len(limited_chunk_ids)}/{len(normalized_chunk_ids)}"
        )
    else:
        truncation_info = ""

    # Update relationship in graph storage
    updated_relationship_data = {
        **current_relationship,
        "description": final_description
        if final_description
        else current_relationship.get("description", ""),
        "keywords": combined_keywords,
        "weight": weight,
        "source_id": GRAPH_FIELD_SEP.join(limited_chunk_ids),
        "file_path": GRAPH_FIELD_SEP.join([fp for fp in file_paths_list if fp])
        if file_paths_list
        else current_relationship.get("file_path", "unknown_source"),
        "truncate": truncation_info,
    }

    # Ensure both endpoint nodes exist before writing the edge back
    # (certain storage backends require pre-existing nodes).
    node_description = (
        updated_relationship_data["description"]
        if updated_relationship_data.get("description")
        else current_relationship.get("description", "")
    )
    node_source_id = updated_relationship_data.get("source_id", "")
    node_file_path = updated_relationship_data.get("file_path", "unknown_source")

    for node_id in {src, tgt}:
        if not (await knowledge_graph_inst.has_node(node_id)):
            node_created_at = int(time.time())
            node_data = {
                "entity_id": node_id,
                "source_id": node_source_id,
                "description": node_description,
                "entity_type": "UNKNOWN",
                "file_path": node_file_path,
                "created_at": node_created_at,
                "truncate": "",
            }
            await knowledge_graph_inst.upsert_node(node_id, node_data=node_data)

            # Update entity_chunks_storage for the newly created entity
            if entity_chunks_storage is not None and limited_chunk_ids:
                await entity_chunks_storage.upsert(
                    {
                        node_id: {
                            "chunk_ids": limited_chunk_ids,
                            "count": len(limited_chunk_ids),
                        }
                    }
                )

            # Update entity_vdb for the newly created entity
            if entities_vdb is not None:
                entity_vdb_id = compute_mdhash_id(node_id, prefix="ent-")
                entity_content = _truncate_vdb_content(
                    f"{node_id}\n{node_description}",
                    global_config,
                    f"entity:{node_id}",
                )
                vdb_data = {
                    entity_vdb_id: {
                        "content": entity_content,
                        "entity_name": node_id,
                        "source_id": node_source_id,
                        "entity_type": "UNKNOWN",
                        "file_path": node_file_path,
                    }
                }
                await safe_vdb_operation_with_exception(
                    operation=lambda payload=vdb_data: entities_vdb.upsert(payload),
                    operation_name="rebuild_added_entity_upsert",
                    entity_name=node_id,
                    max_retries=3,
                    retry_delay=0.1,
                )

    await knowledge_graph_inst.upsert_edge(src, tgt, updated_relationship_data)

    # Update relationship in vector database
    # Sort src and tgt to ensure consistent ordering (smaller string first)
    if src > tgt:
        src, tgt = tgt, src
    try:
        rel_vdb_id = compute_mdhash_id(src + tgt, prefix="rel-")
        rel_vdb_id_reverse = compute_mdhash_id(tgt + src, prefix="rel-")

        # Delete old vector records first (both directions to be safe)
        try:
            await relationships_vdb.delete([rel_vdb_id, rel_vdb_id_reverse])
        except Exception as e:
            logger.debug(
                f"Could not delete old relationship vector records {rel_vdb_id}, {rel_vdb_id_reverse}: {e}"
            )

        # Insert new vector record
        rel_content = f"{combined_keywords}\t{src}\n{tgt}\n{final_description}"
        vdb_data = {
            rel_vdb_id: {
                "src_id": src,
                "tgt_id": tgt,
                "source_id": updated_relationship_data["source_id"],
                "content": rel_content,
                "keywords": combined_keywords,
                "description": final_description,
                "weight": weight,
                "file_path": updated_relationship_data["file_path"],
            }
        }

        # Use safe operation wrapper - VDB failure must throw exception
        await safe_vdb_operation_with_exception(
            operation=lambda: relationships_vdb.upsert(vdb_data),
            operation_name="rebuild_relationship_upsert",
            entity_name=f"{src}-{tgt}",
            max_retries=3,
            retry_delay=0.2,
        )

    except Exception as e:
        error_msg = f"Failed to rebuild relationship storage for `{src}-{tgt}`: {e}"
        logger.error(error_msg)
        raise  # Re-raise exception

    # Log rebuild completion with truncation info
    status_message = f"Rebuild `{src}`~`{tgt}` from {len(chunk_ids)} chunks"
    if truncation_info:
        status_message += f" ({truncation_info})"
    # Add truncation info from apply_source_ids_limit if truncation occurred
    if len(limited_chunk_ids) < len(normalized_chunk_ids):
        truncation_info = (
            f" ({limit_method}:{len(limited_chunk_ids)}/{len(normalized_chunk_ids)})"
        )
        status_message += truncation_info

    logger.info(status_message)

    # Update pipeline status
    if pipeline_status is not None and pipeline_status_lock is not None:
        async with pipeline_status_lock:
            pipeline_status["latest_message"] = status_message
            pipeline_status["history_messages"].append(status_message)


async def _merge_nodes_then_upsert(
    entity_name: str,
    nodes_data: list[dict],
    knowledge_graph_inst: BaseGraphStorage,
    entity_vdb: BaseVectorStorage | None,
    global_config: dict,
    pipeline_status: dict = None,
    pipeline_status_lock=None,
    llm_response_cache: BaseKVStorage | None = None,
    entity_chunks_storage: BaseKVStorage | None = None,
):
    """Get existing nodes from knowledge graph use name,if exists, merge data, else create, then upsert."""
    timing_start = time.perf_counter()
    try:
        already_entity_types = []
        already_source_ids = []
        already_description = []
        already_file_paths = []

        # 1. Get existing node data from knowledge graph
        already_node = await knowledge_graph_inst.get_node(entity_name)
        if already_node:
            existing_entity_type = already_node.get("entity_type")
            # Coerce to str before any string operations: non-string values from
            # API/custom graph paths would otherwise raise TypeError on the comma check.
            if (
                not isinstance(existing_entity_type, str)
                or not existing_entity_type.strip()
            ):
                existing_entity_type = "UNKNOWN"
            # Sanitize entity_type read back from DB to prevent dirty data from propagating
            if "," in existing_entity_type:
                original = existing_entity_type
                tokens = [t.strip() for t in existing_entity_type.split(",")]
                non_empty = [t for t in tokens if t]
                existing_entity_type = non_empty[0] if non_empty else "UNKNOWN"
                logger.warning(
                    f"Entity type read from DB contains comma, taking first non-empty token: '{original}' -> '{existing_entity_type}'"
                )
            already_entity_types.append(existing_entity_type)

            existing_source_id = already_node.get("source_id") or ""
            already_source_ids.extend(existing_source_id.split(GRAPH_FIELD_SEP))

            existing_file_path = already_node.get("file_path") or "unknown_source"
            already_file_paths.extend(existing_file_path.split(GRAPH_FIELD_SEP))

            existing_desc = (already_node.get("description") or "").strip()
            if existing_desc:
                already_description.extend(existing_desc.split(GRAPH_FIELD_SEP))

        new_source_ids = [dp["source_id"] for dp in nodes_data if dp.get("source_id")]

        existing_full_source_ids = []
        if entity_chunks_storage is not None:
            stored_chunks = await entity_chunks_storage.get_by_id(entity_name)
            if stored_chunks and isinstance(stored_chunks, dict):
                existing_full_source_ids = [
                    chunk_id
                    for chunk_id in stored_chunks.get("chunk_ids", [])
                    if chunk_id
                ]

        if not existing_full_source_ids:
            existing_full_source_ids = [
                chunk_id for chunk_id in already_source_ids if chunk_id
            ]

        # 2. Merging new source ids with existing ones
        full_source_ids = merge_source_ids(existing_full_source_ids, new_source_ids)

        if entity_chunks_storage is not None and full_source_ids:
            await entity_chunks_storage.upsert(
                {
                    entity_name: {
                        "chunk_ids": full_source_ids,
                        "count": len(full_source_ids),
                    }
                }
            )

        # 3. Finalize source_id by applying source ids limit
        limit_method = global_config.get("source_ids_limit_method")
        max_source_limit = global_config.get("max_source_ids_per_entity")
        source_ids = apply_source_ids_limit(
            full_source_ids,
            max_source_limit,
            limit_method,
            identifier=f"`{entity_name}`",
        )

        # 4. Only keep nodes not filter by apply_source_ids_limit if limit_method is KEEP
        if limit_method == SOURCE_IDS_LIMIT_METHOD_KEEP:
            allowed_source_ids = set(source_ids)
            filtered_nodes = []
            for dp in nodes_data:
                source_id = dp.get("source_id")
                # Skip descriptions sourced from chunks dropped by the limitation cap
                if (
                    source_id
                    and source_id not in allowed_source_ids
                    and source_id not in existing_full_source_ids
                ):
                    continue
                filtered_nodes.append(dp)
            nodes_data = filtered_nodes
        else:  # In FIFO mode, keep all nodes - truncation happens at source_ids level only
            nodes_data = list(nodes_data)

        # 5. Check if we need to skip summary due to source_ids limit
        if (
            limit_method == SOURCE_IDS_LIMIT_METHOD_KEEP
            and len(existing_full_source_ids) >= max_source_limit
            and not nodes_data
        ):
            if already_node:
                logger.info(
                    f"Skipped `{entity_name}`: KEEP old chunks {already_source_ids}/{len(full_source_ids)}"
                )
                existing_node_data = dict(already_node)
                return existing_node_data
            else:
                logger.error(
                    f"Internal Error: already_node missing for `{entity_name}`"
                )
                raise ValueError(
                    f"Internal Error: already_node missing for `{entity_name}`"
                )

        # 6.1 Finalize source_id
        source_id = GRAPH_FIELD_SEP.join(source_ids)

        # 6.2 Finalize entity type by highest count
        entity_type = sorted(
            Counter(
                [dp["entity_type"] for dp in nodes_data] + already_entity_types
            ).items(),
            key=lambda x: x[1],
            reverse=True,
        )[0][0]

        # 7. Deduplicate nodes by description, keeping first occurrence in the same document
        unique_nodes = {}
        for i, dp in enumerate(nodes_data, start=1):
            desc = dp.get("description")
            if not desc:
                continue
            if desc not in unique_nodes:
                unique_nodes[desc] = dp
            await _cooperative_yield(i, every=32)

        # Sort description by timestamp, then by description length when timestamps are the same
        sorted_nodes = sorted(
            unique_nodes.values(),
            key=lambda x: (x.get("timestamp", 0), -len(x.get("description", ""))),
        )
        sorted_descriptions = [dp["description"] for dp in sorted_nodes]

        # Combine already_description with sorted new sorted descriptions
        description_list = already_description + sorted_descriptions
        if not description_list:
            fallback_description = f"Entity {entity_name}"
            logger.warning(
                f"Entity `{entity_name}` has no description; fallback to `{fallback_description}`"
            )
            description_list = [fallback_description]

        # Check for cancellation before LLM summary
        if pipeline_status is not None and pipeline_status_lock is not None:
            async with pipeline_status_lock:
                if pipeline_status.get("cancellation_requested", False):
                    raise PipelineCancelledException(
                        "User cancelled during entity summary"
                    )

        # 8. Get summary description an LLM usage status
        description, llm_was_used = await _handle_entity_relation_summary(
            "Entity",
            entity_name,
            description_list,
            GRAPH_FIELD_SEP,
            global_config,
            llm_response_cache,
        )

        # 9. Build file_path within MAX_FILE_PATHS
        file_paths_list = []
        seen_paths = set()
        has_placeholder = False  # Indicating file_path has been truncated before

        max_file_paths = global_config.get("max_file_paths", DEFAULT_MAX_FILE_PATHS)
        file_path_placeholder = global_config.get(
            "file_path_more_placeholder", DEFAULT_FILE_PATH_MORE_PLACEHOLDER
        )

        # Collect from already_file_paths, excluding placeholder
        for fp in already_file_paths:
            if fp and fp.startswith(f"...{file_path_placeholder}"):  # Skip placeholders
                has_placeholder = True
                continue
            if fp and fp not in seen_paths:
                file_paths_list.append(fp)
                seen_paths.add(fp)

        # Collect from new data
        for i, dp in enumerate(nodes_data, start=1):
            file_path_item = dp.get("file_path")
            if file_path_item and file_path_item not in seen_paths:
                file_paths_list.append(file_path_item)
                seen_paths.add(file_path_item)
            await _cooperative_yield(i, every=32)

        # Apply count limit
        if len(file_paths_list) > max_file_paths:
            limit_method = global_config.get(
                "source_ids_limit_method", SOURCE_IDS_LIMIT_METHOD_KEEP
            )
            file_path_placeholder = global_config.get(
                "file_path_more_placeholder", DEFAULT_FILE_PATH_MORE_PLACEHOLDER
            )
            # Add + sign to indicate actual file count is higher
            original_count_str = (
                f"{len(file_paths_list)}+"
                if has_placeholder
                else str(len(file_paths_list))
            )

            if limit_method == SOURCE_IDS_LIMIT_METHOD_FIFO:
                # FIFO: keep tail (newest), discard head
                file_paths_list = file_paths_list[-max_file_paths:]
                file_paths_list.append(f"...{file_path_placeholder}...(FIFO)")
            else:
                # KEEP: keep head (earliest), discard tail
                file_paths_list = file_paths_list[:max_file_paths]
                file_paths_list.append(f"...{file_path_placeholder}...(KEEP Old)")

            logger.info(
                f"Limited `{entity_name}`: file_path {original_count_str} -> {max_file_paths} ({limit_method})"
            )
        # Finalize file_path
        file_path = GRAPH_FIELD_SEP.join(file_paths_list)

        # 10.Log based on actual LLM usage
        num_fragment = len(description_list)
        already_fragment = len(already_description)
        if llm_was_used:
            status_message = f"LLMmrg: `{entity_name}` | {already_fragment}+{num_fragment - already_fragment}"
        else:
            status_message = f"Merged: `{entity_name}` | {already_fragment}+{num_fragment - already_fragment}"

        truncation_info = truncation_info_log = ""
        if len(source_ids) < len(full_source_ids):
            # Add truncation info from apply_source_ids_limit if truncation occurred
            truncation_info_log = (
                f"{limit_method} {len(source_ids)}/{len(full_source_ids)}"
            )
            if limit_method == SOURCE_IDS_LIMIT_METHOD_FIFO:
                truncation_info = truncation_info_log
            else:
                truncation_info = "KEEP Old"

        deduplicated_num = already_fragment + len(nodes_data) - num_fragment
        dd_message = ""
        if deduplicated_num > 0:
            # Duplicated description detected across multiple trucks for the same entity
            dd_message = f"dd {deduplicated_num}"

        if dd_message or truncation_info_log:
            status_message += (
                f" ({', '.join(filter(None, [truncation_info_log, dd_message]))})"
            )

        # Add message to pipeline satus when merge happens
        if already_fragment > 0 or llm_was_used:
            logger.info(status_message)
            if pipeline_status is not None and pipeline_status_lock is not None:
                async with pipeline_status_lock:
                    pipeline_status["latest_message"] = status_message
                    pipeline_status["history_messages"].append(status_message)
        else:
            logger.debug(status_message)

        # 11. Update both graph and vector db
        node_data = dict(
            entity_id=entity_name,
            entity_type=entity_type,
            description=description,
            source_id=source_id,
            file_path=file_path,
            created_at=int(time.time()),
            truncate=truncation_info,
        )
        await knowledge_graph_inst.upsert_node(
            entity_name,
            node_data=node_data,
        )
        node_data["entity_name"] = entity_name
        if entity_vdb is not None:
            entity_vdb_id = compute_mdhash_id(str(entity_name), prefix="ent-")
            entity_content = _truncate_vdb_content(
                f"{entity_name}\n{description}",
                global_config,
                f"entity:{entity_name}",
            )
            data_for_vdb = {
                entity_vdb_id: {
                    "entity_name": entity_name,
                    "entity_type": entity_type,
                    "content": entity_content,
                    "source_id": source_id,
                    "file_path": file_path,
                }
            }
            await safe_vdb_operation_with_exception(
                operation=lambda payload=data_for_vdb: entity_vdb.upsert(payload),
                operation_name="entity_upsert",
                entity_name=entity_name,
                max_retries=3,
                retry_delay=0.1,
            )
        return node_data
    finally:
        performance_timing_log(
            "[_merge_nodes_then_upsert] `%s` completed in %.4fs",
            entity_name,
            time.perf_counter() - timing_start,
        )


async def _merge_edges_then_upsert(
    src_id: str,
    tgt_id: str,
    edges_data: list[dict],
    knowledge_graph_inst: BaseGraphStorage,
    relationships_vdb: BaseVectorStorage | None,
    entity_vdb: BaseVectorStorage | None,
    global_config: dict,
    pipeline_status: dict = None,
    pipeline_status_lock=None,
    llm_response_cache: BaseKVStorage | None = None,
    added_entities: list = None,  # New parameter to track entities added during edge processing
    relation_chunks_storage: BaseKVStorage | None = None,
    entity_chunks_storage: BaseKVStorage | None = None,
):
    timing_start = time.perf_counter()
    timing_relation = f"`{src_id}`~`{tgt_id}`"
    try:
        if src_id == tgt_id:
            return None
        relation_key = f"{src_id}->{tgt_id}"

        already_edge = None
        already_weights = []
        already_source_ids = []
        already_description = []
        already_keywords = []
        already_file_paths = []

        # 1. Get existing edge data from graph storage
        if await knowledge_graph_inst.has_edge(src_id, tgt_id):
            already_edge = await knowledge_graph_inst.get_edge(src_id, tgt_id)
            # Handle the case where get_edge returns None or missing fields
            if already_edge:
                # Get weight with default 1.0 if missing
                already_weights.append(already_edge.get("weight", 1.0))

                # Get source_id with empty string default if missing or None
                if already_edge.get("source_id") is not None:
                    already_source_ids.extend(
                        already_edge["source_id"].split(GRAPH_FIELD_SEP)
                    )

                # Get file_path with empty string default if missing or None
                if already_edge.get("file_path") is not None:
                    already_file_paths.extend(
                        already_edge["file_path"].split(GRAPH_FIELD_SEP)
                    )

                # Get description with empty string default if missing or None
                if already_edge.get("description") is not None:
                    already_description.extend(
                        already_edge["description"].split(GRAPH_FIELD_SEP)
                    )

                # Get keywords with empty string default if missing or None
                if already_edge.get("keywords") is not None:
                    already_keywords.extend(
                        split_string_by_multi_markers(
                            already_edge["keywords"], [GRAPH_FIELD_SEP]
                        )
                    )

        new_source_ids = [dp["source_id"] for dp in edges_data if dp.get("source_id")]

        storage_key = make_relation_chunk_key(src_id, tgt_id)
        existing_full_source_ids = []
        if relation_chunks_storage is not None:
            stored_chunks = await relation_chunks_storage.get_by_id(storage_key)
            if stored_chunks and isinstance(stored_chunks, dict):
                existing_full_source_ids = [
                    chunk_id
                    for chunk_id in stored_chunks.get("chunk_ids", [])
                    if chunk_id
                ]

        if not existing_full_source_ids:
            existing_full_source_ids = [
                chunk_id for chunk_id in already_source_ids if chunk_id
            ]

        # 2. Merge new source ids with existing ones
        full_source_ids = merge_source_ids(existing_full_source_ids, new_source_ids)

        if relation_chunks_storage is not None and full_source_ids:
            await relation_chunks_storage.upsert(
                {
                    storage_key: {
                        "chunk_ids": full_source_ids,
                        "count": len(full_source_ids),
                    }
                }
            )

        # 3. Finalize source_id by applying source ids limit
        limit_method = global_config.get("source_ids_limit_method")
        max_source_limit = global_config.get("max_source_ids_per_relation")
        source_ids = apply_source_ids_limit(
            full_source_ids,
            max_source_limit,
            limit_method,
            identifier=f"`{src_id}`~`{tgt_id}`",
        )
        limit_method = (
            global_config.get("source_ids_limit_method") or SOURCE_IDS_LIMIT_METHOD_KEEP
        )

        # 4. Only keep edges with source_id in the final source_ids list if in KEEP mode
        if limit_method == SOURCE_IDS_LIMIT_METHOD_KEEP:
            allowed_source_ids = set(source_ids)
            filtered_edges = []
            for dp in edges_data:
                source_id = dp.get("source_id")
                # Skip relationship fragments sourced from chunks dropped by keep oldest cap
                if (
                    source_id
                    and source_id not in allowed_source_ids
                    and source_id not in existing_full_source_ids
                ):
                    continue
                filtered_edges.append(dp)
            edges_data = filtered_edges
        else:  # In FIFO mode, keep all edges - truncation happens at source_ids level only
            edges_data = list(edges_data)

        # 5. Check if we need to skip summary due to source_ids limit
        if (
            limit_method == SOURCE_IDS_LIMIT_METHOD_KEEP
            and len(existing_full_source_ids) >= max_source_limit
            and not edges_data
        ):
            if already_edge:
                logger.info(
                    f"Skipped `{src_id}`~`{tgt_id}`: KEEP old chunks  {already_source_ids}/{len(full_source_ids)}"
                )
                existing_edge_data = dict(already_edge)
                return existing_edge_data
            else:
                logger.error(
                    f"Internal Error: already_node missing for `{src_id}`~`{tgt_id}`"
                )
                raise ValueError(
                    f"Internal Error: already_node missing for `{src_id}`~`{tgt_id}`"
                )

        # 6.1 Finalize source_id
        source_id = GRAPH_FIELD_SEP.join(source_ids)

        # 6.2 Finalize weight by summing new edges and existing weights
        weight = sum([dp["weight"] for dp in edges_data] + already_weights)

        # 6.2 Finalize keywords by merging existing and new keywords
        all_keywords = set()
        # Process already_keywords (which are comma-separated)
        for i, keyword_str in enumerate(already_keywords, start=1):
            if keyword_str:  # Skip empty strings
                all_keywords.update(
                    k.strip() for k in keyword_str.split(",") if k.strip()
                )
            await _cooperative_yield(i, every=32)
        # Process new keywords from edges_data
        for i, edge in enumerate(edges_data, start=1):
            if edge.get("keywords"):
                all_keywords.update(
                    k.strip() for k in edge["keywords"].split(",") if k.strip()
                )
            await _cooperative_yield(i, every=32)
        # Join all unique keywords with commas
        keywords = ",".join(sorted(all_keywords))

        # 7. Deduplicate by description, keeping first occurrence in the same document
        unique_edges = {}
        for i, dp in enumerate(edges_data, start=1):
            description_value = dp.get("description")
            if not description_value:
                continue
            if description_value not in unique_edges:
                unique_edges[description_value] = dp
            await _cooperative_yield(i, every=32)

        # Sort description by timestamp, then by description length (largest to smallest) when timestamps are the same
        sorted_edges = sorted(
            unique_edges.values(),
            key=lambda x: (x.get("timestamp", 0), -len(x.get("description", ""))),
        )
        sorted_descriptions = [dp["description"] for dp in sorted_edges]

        # Combine already_description with sorted new descriptions
        description_list = already_description + sorted_descriptions
        if not description_list:
            logger.error(f"Relation {src_id}~{tgt_id} has no description")
            raise ValueError(f"Relation {src_id}~{tgt_id} has no description")

        # Check for cancellation before LLM summary
        if pipeline_status is not None and pipeline_status_lock is not None:
            async with pipeline_status_lock:
                if pipeline_status.get("cancellation_requested", False):
                    raise PipelineCancelledException(
                        "User cancelled during relation summary"
                    )

        # 8. Get summary description an LLM usage status
        description, llm_was_used = await _handle_entity_relation_summary(
            "Relation",
            f"({src_id}, {tgt_id})",
            description_list,
            GRAPH_FIELD_SEP,
            global_config,
            llm_response_cache,
        )

        # 9. Build file_path within MAX_FILE_PATHS limit
        file_paths_list = []
        seen_paths = set()
        has_placeholder = False  # Track if already_file_paths contains placeholder

        max_file_paths = global_config.get("max_file_paths", DEFAULT_MAX_FILE_PATHS)
        file_path_placeholder = global_config.get(
            "file_path_more_placeholder", DEFAULT_FILE_PATH_MORE_PLACEHOLDER
        )

        # Collect from already_file_paths, excluding placeholder
        for fp in already_file_paths:
            # Check if this is a placeholder record
            if fp and fp.startswith(f"...{file_path_placeholder}"):  # Skip placeholders
                has_placeholder = True
                continue
            if fp and fp not in seen_paths:
                file_paths_list.append(fp)
                seen_paths.add(fp)

        # Collect from new data
        for i, dp in enumerate(edges_data, start=1):
            file_path_item = dp.get("file_path")
            if file_path_item and file_path_item not in seen_paths:
                file_paths_list.append(file_path_item)
                seen_paths.add(file_path_item)
            await _cooperative_yield(i, every=32)
        # Apply count limit
        if len(file_paths_list) > max_file_paths:
            limit_method = global_config.get(
                "source_ids_limit_method", SOURCE_IDS_LIMIT_METHOD_KEEP
            )

            # Add + sign to indicate actual file count is higher
            original_count_str = (
                f"{len(file_paths_list)}+"
                if has_placeholder
                else str(len(file_paths_list))
            )

            if limit_method == SOURCE_IDS_LIMIT_METHOD_FIFO:
                # FIFO: keep tail (newest), discard head
                file_paths_list = file_paths_list[-max_file_paths:]
                file_paths_list.append(f"...{file_path_placeholder}...(FIFO)")
            else:
                # KEEP: keep head (earliest), discard tail
                file_paths_list = file_paths_list[:max_file_paths]
                file_paths_list.append(f"...{file_path_placeholder}...(KEEP Old)")

            logger.info(
                f"Limited `{src_id}`~`{tgt_id}`: file_path {original_count_str} -> {max_file_paths} ({limit_method})"
            )
        # Finalize file_path
        file_path = GRAPH_FIELD_SEP.join(file_paths_list)

        # 10. Log based on actual LLM usage
        num_fragment = len(description_list)
        already_fragment = len(already_description)
        if llm_was_used:
            status_message = f"LLMmrg: `{src_id}`~`{tgt_id}` | {already_fragment}+{num_fragment - already_fragment}"
        else:
            status_message = f"Merged: `{src_id}`~`{tgt_id}` | {already_fragment}+{num_fragment - already_fragment}"

        truncation_info = truncation_info_log = ""
        if len(source_ids) < len(full_source_ids):
            # Add truncation info from apply_source_ids_limit if truncation occurred
            truncation_info_log = (
                f"{limit_method} {len(source_ids)}/{len(full_source_ids)}"
            )
            if limit_method == SOURCE_IDS_LIMIT_METHOD_FIFO:
                truncation_info = truncation_info_log
            else:
                truncation_info = "KEEP Old"

        deduplicated_num = already_fragment + len(edges_data) - num_fragment
        dd_message = ""
        if deduplicated_num > 0:
            # Duplicated description detected across multiple trucks for the same entity
            dd_message = f"dd {deduplicated_num}"

        if dd_message or truncation_info_log:
            status_message += (
                f" ({', '.join(filter(None, [truncation_info_log, dd_message]))})"
            )

        # Add message to pipeline satus when merge happens
        if already_fragment > 0 or llm_was_used:
            logger.info(status_message)
            if pipeline_status is not None and pipeline_status_lock is not None:
                async with pipeline_status_lock:
                    pipeline_status["latest_message"] = status_message
                    pipeline_status["history_messages"].append(status_message)
        else:
            logger.debug(status_message)

        # 11. Update both graph and vector db
        for need_insert_id in [src_id, tgt_id]:
            # Optimization: Use get_node instead of has_node + get_node
            existing_node = await knowledge_graph_inst.get_node(need_insert_id)

            if existing_node is None:
                # Node doesn't exist - create new node
                node_created_at = int(time.time())
                node_data = {
                    "entity_id": need_insert_id,
                    "source_id": source_id,
                    "description": description,
                    "entity_type": "UNKNOWN",
                    "file_path": file_path,
                    "created_at": node_created_at,
                    "truncate": "",
                }
                await knowledge_graph_inst.upsert_node(
                    need_insert_id, node_data=node_data
                )

                # Update entity_chunks_storage for the newly created entity
                if entity_chunks_storage is not None:
                    chunk_ids = [chunk_id for chunk_id in full_source_ids if chunk_id]
                    if chunk_ids:
                        await entity_chunks_storage.upsert(
                            {
                                need_insert_id: {
                                    "chunk_ids": chunk_ids,
                                    "count": len(chunk_ids),
                                }
                            }
                        )

                if entity_vdb is not None:
                    entity_vdb_id = compute_mdhash_id(need_insert_id, prefix="ent-")
                    entity_content = _truncate_vdb_content(
                        f"{need_insert_id}\n{description}",
                        global_config,
                        f"entity:{need_insert_id}",
                    )
                    vdb_data = {
                        entity_vdb_id: {
                            "content": entity_content,
                            "entity_name": need_insert_id,
                            "source_id": source_id,
                            "entity_type": "UNKNOWN",
                            "file_path": file_path,
                        }
                    }
                    await safe_vdb_operation_with_exception(
                        operation=lambda payload=vdb_data: entity_vdb.upsert(payload),
                        operation_name="added_entity_upsert",
                        entity_name=f"{need_insert_id} [relation:{relation_key}]",
                        max_retries=3,
                        retry_delay=0.1,
                        timeout_seconds=_get_relationship_vdb_timeout_seconds(
                            global_config
                        ),
                        log_start=False,
                        success_log_threshold_seconds=5.0,
                    )

                # Track entities added during edge processing
                if added_entities is not None:
                    entity_data = {
                        "entity_name": need_insert_id,
                        "entity_type": "UNKNOWN",
                        "description": description,
                        "source_id": source_id,
                        "file_path": file_path,
                        "created_at": node_created_at,
                    }
                    added_entities.append(entity_data)
            else:
                # Node exists - update its source_ids by merging with new source_ids
                updated = False  # Track if any update occurred

                # 1. Get existing full source_ids from entity_chunks_storage
                existing_full_source_ids = []
                if entity_chunks_storage is not None:
                    stored_chunks = await entity_chunks_storage.get_by_id(
                        need_insert_id
                    )
                    if stored_chunks and isinstance(stored_chunks, dict):
                        existing_full_source_ids = [
                            chunk_id
                            for chunk_id in stored_chunks.get("chunk_ids", [])
                            if chunk_id
                        ]

                # If not in entity_chunks_storage, get from graph database
                if not existing_full_source_ids:
                    if existing_node.get("source_id"):
                        existing_full_source_ids = existing_node["source_id"].split(
                            GRAPH_FIELD_SEP
                        )

                # 2. Merge with new source_ids from this relationship
                new_source_ids_from_relation = [
                    chunk_id for chunk_id in source_ids if chunk_id
                ]
                merged_full_source_ids = merge_source_ids(
                    existing_full_source_ids, new_source_ids_from_relation
                )

                # 3. Save merged full list to entity_chunks_storage (conditional)
                if (
                    entity_chunks_storage is not None
                    and merged_full_source_ids != existing_full_source_ids
                ):
                    updated = True
                    await entity_chunks_storage.upsert(
                        {
                            need_insert_id: {
                                "chunk_ids": merged_full_source_ids,
                                "count": len(merged_full_source_ids),
                            }
                        }
                    )

                # 4. Apply source_ids limit for graph and vector db
                limit_method = global_config.get(
                    "source_ids_limit_method", SOURCE_IDS_LIMIT_METHOD_KEEP
                )
                max_source_limit = global_config.get("max_source_ids_per_entity")
                limited_source_ids = apply_source_ids_limit(
                    merged_full_source_ids,
                    max_source_limit,
                    limit_method,
                    identifier=f"`{need_insert_id}`",
                )

                # 5. Update graph database and vector database with limited source_ids (conditional)
                limited_source_id_str = GRAPH_FIELD_SEP.join(limited_source_ids)

                if limited_source_id_str != existing_node.get("source_id", ""):
                    updated = True
                    updated_node_data = {
                        **existing_node,
                        "source_id": limited_source_id_str,
                    }
                    await knowledge_graph_inst.upsert_node(
                        need_insert_id, node_data=updated_node_data
                    )

                    # Update vector database
                    if entity_vdb is not None:
                        entity_vdb_id = compute_mdhash_id(need_insert_id, prefix="ent-")
                        entity_content = (
                            f"{need_insert_id}\n{existing_node.get('description', '')}"
                        )
                        vdb_data = {
                            entity_vdb_id: {
                                "content": entity_content,
                                "entity_name": need_insert_id,
                                "source_id": limited_source_id_str,
                                "entity_type": existing_node.get(
                                    "entity_type", "UNKNOWN"
                                ),
                                "file_path": existing_node.get(
                                    "file_path", "unknown_source"
                                ),
                            }
                        }
                    await safe_vdb_operation_with_exception(
                        operation=lambda payload=vdb_data: entity_vdb.upsert(payload),
                        operation_name="existing_entity_update",
                        entity_name=f"{need_insert_id} [relation:{relation_key}]",
                        max_retries=3,
                        retry_delay=0.1,
                        timeout_seconds=_get_relationship_vdb_timeout_seconds(
                            global_config
                        ),
                        log_start=False,
                        success_log_threshold_seconds=5.0,
                    )

                # 6. Log once at the end if any update occurred
                if updated:
                    status_message = (
                        f"Chunks appended from relation: `{need_insert_id}`"
                    )
                    logger.info(status_message)
                    if pipeline_status is not None and pipeline_status_lock is not None:
                        async with pipeline_status_lock:
                            pipeline_status["latest_message"] = status_message
                            pipeline_status["history_messages"].append(status_message)

        edge_created_at = int(time.time())
        edge_upsert_started = time.perf_counter()
        await knowledge_graph_inst.upsert_edge(
            src_id,
            tgt_id,
            edge_data=dict(
                weight=weight,
                description=description,
                keywords=keywords,
                source_id=source_id,
                file_path=file_path,
                created_at=edge_created_at,
                truncate=truncation_info,
            ),
        )
        edge_upsert_elapsed = time.perf_counter() - edge_upsert_started
        if edge_upsert_elapsed >= 5.0:
            logger.info(
                "Graph edge upsert slow for `%s` in %.2fs",
                relation_key,
                edge_upsert_elapsed,
            )

        edge_data = dict(
            src_id=src_id,
            tgt_id=tgt_id,
            description=description,
            keywords=keywords,
            source_id=source_id,
            file_path=file_path,
            created_at=edge_created_at,
            truncate=truncation_info,
            weight=weight,
        )

        # Sort src_id and tgt_id to ensure consistent ordering (smaller string first)
        if src_id > tgt_id:
            src_id, tgt_id = tgt_id, src_id

        if relationships_vdb is not None:
            rel_vdb_id = compute_mdhash_id(src_id + tgt_id, prefix="rel-")
            rel_vdb_id_reverse = compute_mdhash_id(tgt_id + src_id, prefix="rel-")
            try:
                await relationships_vdb.delete([rel_vdb_id, rel_vdb_id_reverse])
            except Exception as e:
                logger.debug(
                    f"Could not delete old relationship vector records {rel_vdb_id}, {rel_vdb_id_reverse}: {e}"
                )
            rel_content = _truncate_vdb_content(
                f"{keywords}\t{src_id}\n{tgt_id}\n{description}",
                global_config,
                f"relationship:{src_id}-{tgt_id}",
            )
            vdb_data = {
                rel_vdb_id: {
                    "src_id": src_id,
                    "tgt_id": tgt_id,
                    "source_id": source_id,
                    "content": rel_content,
                    "keywords": keywords,
                    "description": description,
                    "weight": weight,
                    "file_path": file_path,
                }
            }
            relation_status_message = f"Upserting relation VDB: `{relation_key}`"
            logger.info(relation_status_message)
            if pipeline_status is not None and pipeline_status_lock is not None:
                async with pipeline_status_lock:
                    pipeline_status["latest_message"] = relation_status_message
            await safe_vdb_operation_with_exception(
                operation=lambda payload=vdb_data: relationships_vdb.upsert(payload),
                operation_name="relationship_upsert",
                entity_name=relation_key,
                max_retries=3,
                retry_delay=0.2,
                timeout_seconds=_get_relationship_vdb_timeout_seconds(global_config),
                log_start=False,
                success_log_threshold_seconds=5.0,
            )

        return edge_data
    finally:
        performance_timing_log(
            "[_merge_edges_then_upsert] %s completed in %.4fs",
            timing_relation,
            time.perf_counter() - timing_start,
        )


# ==================== 实体和关系合并（知识图谱构建核心） ====================

async def merge_nodes_and_edges(
    chunk_results: list,
    knowledge_graph_inst: BaseGraphStorage,
    entity_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    global_config: dict[str, str],
    full_entities_storage: BaseKVStorage = None,
    full_relations_storage: BaseKVStorage = None,
    doc_id: str = None,
    pipeline_status: dict = None,
    pipeline_status_lock=None,
    llm_response_cache: BaseKVStorage | None = None,
    entity_chunks_storage: BaseKVStorage | None = None,
    relation_chunks_storage: BaseKVStorage | None = None,
    current_file_number: int = 0,
    total_files: int = 0,
    file_path: str = "unknown_source",
) -> None:
    """两阶段合并：先处理所有实体，再处理所有关系

    【这是知识图谱构建的核心函数】
    在 extract_entities 提取出实体和关系后，本函数负责将它们合并到知识图谱中。

    【为什么需要合并？】
    同一个实体可能在多个文本块中被提到（如"张三"出现在第1段和第5段），
    合并操作会将这些重复的实体整合为一个，并汇总所有描述信息。

    【三阶段处理流程】
    1. 阶段一（Phase 1）：并发处理所有实体 → 合并同名实体的描述
    2. 阶段二（Phase 2）：并发处理所有关系 → 合并相同关系的描述
    3. 阶段三（Phase 3）：更新文档的实体/关系索引存储

    【并发控制】
    - 使用 asyncio.Semaphore 限制同时进行的 LLM 调用数量
    - 使用 get_storage_keyed_lock 防止同名实体/关系被并发修改

    参数:
        chunk_results: 提取结果列表 [(maybe_nodes, maybe_edges), ...]
        knowledge_graph_inst: 知识图谱存储实例
        entity_vdb: 实体向量数据库（存储实体的嵌入向量）
        relationships_vdb: 关系向量数据库（存储关系的嵌入向量）
        global_config: 全局配置字典
        full_entities_storage: 文档实体列表存储（记录每个文档包含哪些实体）
        full_relations_storage: 文档关系列表存储（记录每个文档包含哪些关系）
        doc_id: 文档 ID（用于存储索引）
        pipeline_status: 管道状态字典（进度报告）
        pipeline_status_lock: 管道状态锁（防止并发修改状态）
        llm_response_cache: LLM 响应缓存
        entity_chunks_storage: 实体-文本块关联存储
        relation_chunks_storage: 关系-文本块关联存储
        current_file_number: 当前文件编号（用于日志）
        total_files: 总文件数（用于日志）
        file_path: 文件路径（用于日志）
    """

    # 在合并开始前检查是否被用户取消
    if pipeline_status is not None and pipeline_status_lock is not None:
        async with pipeline_status_lock:
            if pipeline_status.get("cancellation_requested", False):
                raise PipelineCancelledException("User cancelled during merge phase")

    # 收集所有文本块中的节点和边
    # 【defaultdict(list)】当访问不存在的键时，自动创建空列表
    all_nodes = defaultdict(list)   # {实体名: [实体数据列表]}
    all_edges = defaultdict(list)   # {(实体A, 实体B): [关系数据列表]}

    # 遍历每个文本块的提取结果，汇总所有实体和关系
    for i, (maybe_nodes, maybe_edges) in enumerate(chunk_results, start=1):
        # 收集节点：将同名实体的所有出现合并到一个列表中
        for entity_name, entities in maybe_nodes.items():
            all_nodes[entity_name].extend(entities)

        # 收集边：对边键排序（确保无向图中 A->B 和 B->A 被视为同一条边）
        for edge_key, edges in maybe_edges.items():
            sorted_edge_key = tuple(sorted(edge_key))  # 排序确保一致性
            all_edges[sorted_edge_key].extend(edges)
        # 每处理 32 个块让出一次事件循环（防止阻塞其他协程）
        await _cooperative_yield(i, every=32)

    # 统计实体和关系的总数（用于日志显示）
    total_entities_count = len(all_nodes)
    total_relations_count = len(all_edges)

    # 记录合并进度到日志和管道状态
    log_message = f"Merging stage {current_file_number}/{total_files}: {file_path}"
    logger.info(log_message)
    async with pipeline_status_lock:
        pipeline_status["latest_message"] = log_message
        pipeline_status["history_messages"].append(log_message)

    # 获取最大异步任务数限制（用于 Semaphore 并发控制）
    # 【Semaphore（信号量）】限制同时运行的协程数量，防止 LLM API 过载
    graph_max_async = global_config.get("llm_model_max_async", 4) * 2
    semaphore = asyncio.Semaphore(graph_max_async)

    # ===== 阶段一：并发处理所有实体 =====
    log_message = f"Phase 1: Processing {total_entities_count} entities from {doc_id} (async: {graph_max_async})"
    logger.info(log_message)
    async with pipeline_status_lock:
        pipeline_status["latest_message"] = log_message
        pipeline_status["history_messages"].append(log_message)

    async def _locked_process_entity_name(entity_name, entities):
        """带锁的实体处理协程（确保同名实体不会被并发修改）"""
        async with semaphore:  # 获取信号量（限制并发数）
            # 处理前检查是否被取消
            if pipeline_status is not None and pipeline_status_lock is not None:
                async with pipeline_status_lock:
                    if pipeline_status.get("cancellation_requested", False):
                        raise PipelineCancelledException(
                            "User cancelled during entity merge"
                        )

            # 构建命名空间（用于区分不同工作区的锁）
            workspace = global_config.get("workspace", "")
            namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"
            # 获取实体名称级别的锁（防止多个协程同时修改同一个实体）
            async with get_storage_keyed_lock(
                [entity_name], namespace=namespace, enable_logging=False
            ):
                try:
                    logger.debug(f"Processing entity {entity_name}")
                    # 调用合并函数：将同名实体的多次出现合并为一个节点
                    entity_data = await _merge_nodes_then_upsert(
                        entity_name,
                        entities,
                        knowledge_graph_inst,
                        entity_vdb,
                        global_config,
                        pipeline_status,
                        pipeline_status_lock,
                        llm_response_cache,
                        entity_chunks_storage,
                    )

                    return entity_data

                except Exception as e:
                    error_msg = f"Error processing entity `{entity_name}`: {e}"
                    logger.error(error_msg)

                    # 尝试更新管道状态（不让状态更新失败影响主异常）
                    try:
                        if (
                            pipeline_status is not None
                            and pipeline_status_lock is not None
                        ):
                            async with pipeline_status_lock:
                                pipeline_status["latest_message"] = error_msg
                                pipeline_status["history_messages"].append(error_msg)
                    except Exception as status_error:
                        logger.error(
                            f"Failed to update pipeline status: {status_error}"
                        )

                    # 重新抛出带前缀的异常（方便定位是哪个实体出错）
                    prefixed_exception = create_prefixed_exception(
                        e, f"`{entity_name}`"
                    )
                    raise prefixed_exception from e

    # 创建实体处理任务（每个实体一个异步任务）
    entity_tasks = []
    for i, (entity_name, entities) in enumerate(all_nodes.items(), start=1):
        # asyncio.create_task 创建并发任务（不等待完成，立即返回）
        task = asyncio.create_task(_locked_process_entity_name(entity_name, entities))
        entity_tasks.append(task)
        await _cooperative_yield(i, every=16)

    # 执行实体任务并处理错误
    processed_entities = []
    if entity_tasks:
        # asyncio.wait 等待所有任务，FIRST_EXCEPTION 表示遇到第一个异常就返回
        done, pending = await asyncio.wait(
            entity_tasks, return_when=asyncio.FIRST_EXCEPTION
        )

        first_exception = None
        processed_entities = []

        # 收集已完成任务的结果
        for i, task in enumerate(done, start=1):
            try:
                result = task.result()  # 获取任务返回值（如果任务抛出异常，这里会重新抛出）
            except BaseException as e:
                if first_exception is None:
                    first_exception = e  # 记录第一个异常
            else:
                processed_entities.append(result)  # 收集成功的结果
            await _cooperative_yield(i, every=32)

        # 如果有未完成的任务（因为某个任务失败导致提前返回），取消它们
        if pending:
            for task in pending:
                task.cancel()  # 取消未完成的任务
            # 等待取消完成，收集可能的结果
            pending_results = await asyncio.gather(*pending, return_exceptions=True)
            for result in pending_results:
                if isinstance(result, BaseException):
                    if first_exception is None:
                        first_exception = result
                else:
                    processed_entities.append(result)

        # 如果有异常，向上抛出
        if first_exception is not None:
            raise first_exception

        # 让出事件循环（确保其他协程有机会运行）
        await asyncio.sleep(0)

    # ===== 阶段二：并发处理所有关系 =====
    log_message = f"Phase 2: Processing {total_relations_count} relations from {doc_id} (async: {graph_max_async})"
    logger.info(log_message)
    async with pipeline_status_lock:
        pipeline_status["latest_message"] = log_message
        pipeline_status["history_messages"].append(log_message)

    async def _locked_process_edges(edge_key, edges):
        """带锁的关系处理协程（确保同一对实体之间的关系不会被并发修改）"""
        async with semaphore:  # 获取信号量
            # 处理前检查是否被取消
            if pipeline_status is not None and pipeline_status_lock is not None:
                async with pipeline_status_lock:
                    if pipeline_status.get("cancellation_requested", False):
                        raise PipelineCancelledException(
                            "User cancelled during relation merge"
                        )

            # 构建命名空间和边标签
            workspace = global_config.get("workspace", "")
            namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"
            sorted_edge_key = sorted([edge_key[0], edge_key[1]])  # 排序确保一致性
            edge_label = _format_relation_edge_label(edge_key)  # 用于日志显示

            # 获取边级别的锁（防止并发修改同一对实体的关系）
            async with get_storage_keyed_lock(
                sorted_edge_key,
                namespace=namespace,
                enable_logging=False,
            ):
                try:
                    added_entities = []  # 跟踪在边处理过程中新增的实体

                    # 调用合并函数：将同一对实体之间的多条关系合并为一条边
                    edge_data = await _merge_edges_then_upsert(
                        edge_key[0],
                        edge_key[1],
                        edges,
                        knowledge_graph_inst,
                        relationships_vdb,
                        entity_vdb,
                        global_config,
                        pipeline_status,
                        pipeline_status_lock,
                        llm_response_cache,
                        added_entities,  # 传入列表以收集新增实体
                        relation_chunks_storage,
                        entity_chunks_storage,
                    )

                    if edge_data is None:
                        return None, []

                    return edge_data, added_entities

                except Exception as e:
                    error_msg = f"Error processing relation `{edge_label}`: {e}"
                    logger.error(error_msg)

                    # 尝试更新管道状态
                    try:
                        if (
                            pipeline_status is not None
                            and pipeline_status_lock is not None
                        ):
                            async with pipeline_status_lock:
                                pipeline_status["latest_message"] = error_msg
                                pipeline_status["history_messages"].append(error_msg)
                    except Exception as status_error:
                        logger.error(
                            f"Failed to update pipeline status: {status_error}"
                        )

                    # 重新抛出带前缀的异常
                    prefixed_exception = create_prefixed_exception(e, f"{edge_label}")
                    raise prefixed_exception from e

    # 创建关系处理任务
    edge_tasks = []
    edge_task_labels: dict[asyncio.Task, str] = {}  # 任务到标签的映射（用于日志）
    for i, (edge_key, edges) in enumerate(all_edges.items(), start=1):
        task = asyncio.create_task(_locked_process_edges(edge_key, edges))
        edge_tasks.append(task)
        edge_task_labels[task] = _format_relation_edge_label(edge_key)
        await _cooperative_yield(i, every=32)

    # 执行关系任务并处理错误
    processed_edges = []       # 成功处理的关系列表
    all_added_entities = []   # 在关系处理过程中新增的实体列表

    if edge_tasks:
        done, pending = await asyncio.wait(
            edge_tasks, return_when=asyncio.FIRST_EXCEPTION
        )

        first_exception = None

        # 收集已完成任务的结果
        for i, task in enumerate(done, start=1):
            try:
                edge_data, added_entities = task.result()
            except BaseException as e:
                if first_exception is None:
                    first_exception = e
            else:
                if edge_data is not None:
                    processed_edges.append(edge_data)
                all_added_entities.extend(added_entities)
            await _cooperative_yield(i, every=32)

        # 处理未完成的任务
        if pending:
            # 记录未完成的任务标签（用于调试）
            pending_labels = [
                edge_task_labels.get(task, "<unknown>") for task in pending
            ]
            preview = ", ".join(pending_labels[:10])
            if len(pending_labels) > 10:
                preview += f", ... (+{len(pending_labels) - 10} more)"
            logger.warning(
                "Phase 2 pending relation tasks for %s: %s",
                doc_id,
                preview or "<none>",
            )
            # 取消并等待所有未完成任务
            for task in pending:
                task.cancel()
            pending_results = await asyncio.gather(*pending, return_exceptions=True)
            for result in pending_results:
                if isinstance(result, BaseException):
                    if first_exception is None:
                        first_exception = result
                else:
                    edge_data, added_entities = result
                    if edge_data is not None:
                        processed_edges.append(edge_data)
                    all_added_entities.extend(added_entities)

            logger.info(
                "Phase 2 pending relation tasks drained for %s: collected_edges=%d collected_added_entities=%d",
                doc_id,
                len(processed_edges),
                len(all_added_entities),
            )

        if first_exception is not None:
            raise first_exception

        logger.info(
            "Phase 2 relation processing completed for %s: edges=%d added_entities=%d",
            doc_id,
            len(processed_edges),
            len(all_added_entities),
        )
        await asyncio.sleep(0)

    # ===== 阶段三：更新文档的实体和关系索引存储 =====
    # 【作用】记录每个文档包含哪些实体和关系，用于后续的文档删除操作
    if full_entities_storage and full_relations_storage and doc_id:
        try:
            # 合并所有实体：原始实体 + 在关系处理过程中新增的实体
            final_entity_names = set()  # 使用集合去重

            # 添加阶段一处理的实体
            for i, entity_data in enumerate(processed_entities, start=1):
                if entity_data and entity_data.get("entity_name"):
                    final_entity_names.add(entity_data["entity_name"])
                await _cooperative_yield(i, every=32)

            # 添加在关系处理过程中新增的实体（如关系端点不存在时会自动创建）
            for i, added_entity in enumerate(all_added_entities, start=1):
                if added_entity and added_entity.get("entity_name"):
                    final_entity_names.add(added_entity["entity_name"])
                await _cooperative_yield(i, every=32)

            # 收集所有关系对
            final_relation_pairs = set()
            for i, edge_data in enumerate(processed_edges, start=1):
                if edge_data:
                    src_id = edge_data.get("src_id")
                    tgt_id = edge_data.get("tgt_id")
                    if src_id and tgt_id:
                        # 排序确保 (A,B) 和 (B,A) 被视为同一对
                        relation_pair = tuple(sorted([src_id, tgt_id]))
                        final_relation_pairs.add(relation_pair)
                await _cooperative_yield(i, every=32)

            # 记录日志
            log_message = f"Phase 3: Updating final {len(final_entity_names)}({len(processed_entities)}+{len(all_added_entities)}) entities and  {len(final_relation_pairs)} relations from {doc_id}"
            logger.info(log_message)
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = log_message
                pipeline_status["history_messages"].append(log_message)

            # 更新存储：将实体名称列表写入 full_entities_storage
            if final_entity_names:
                await full_entities_storage.upsert(
                    {
                        doc_id: {
                            "entity_names": list(final_entity_names),
                            "count": len(final_entity_names),
                        }
                    }
                )

            # 更新存储：将关系对列表写入 full_relations_storage
            if final_relation_pairs:
                await full_relations_storage.upsert(
                    {
                        doc_id: {
                            "relation_pairs": [
                                list(pair) for pair in final_relation_pairs
                            ],
                            "count": len(final_relation_pairs),
                        }
                    }
                )

            logger.debug(
                f"Updated entity-relation index for document {doc_id}: {len(final_entity_names)} entities (original: {len(processed_entities)}, added: {len(all_added_entities)}), {len(final_relation_pairs)} relations"
            )

        except Exception as e:
            logger.error(
                f"Failed to update entity-relation index for document {doc_id}: {e}"
            )
            # 不抛出异常，避免影响主流程（索引更新失败不应导致整个插入失败）

    # 记录合并完成的最终统计
    log_message = f"Completed merging: {len(processed_entities)} entities, {len(all_added_entities)} extra entities, {len(processed_edges)} relations"
    logger.info(log_message)
    async with pipeline_status_lock:
        pipeline_status["latest_message"] = log_message
        pipeline_status["history_messages"].append(log_message)


# ==================== 实体和关系提取（核心函数） ====================

async def extract_entities(
    chunks: dict[str, TextChunkSchema],
    global_config: dict[str, str],
    pipeline_status: dict = None,
    pipeline_status_lock=None,
    llm_response_cache: BaseKVStorage | None = None,
    text_chunks_storage: BaseKVStorage | None = None,
) -> list:
    """从文本块中提取实体和关系

    【这是 LightRAG 最核心的函数之一】
    工作流程：
    1. 遍历所有文本块
    2. 对每个文本块，构建提示词发送给 LLM
    3. LLM 返回提取的实体和关系
    4. 解析 LLM 响应，提取结构化数据
    5. 返回所有提取的实体和关系

    【什么是实体和关系？】
    - 实体：文本中的人名、地名、组织、概念等
      例如："张三"、"北京"、"人工智能"
    - 关系：实体之间的联系
      例如："张三 就职于 公司A"、"北京 是首都 中国"

    参数:
        chunks: 文本块字典 {chunk_id: {tokens, content, full_doc_id, ...}}
        global_config: 全局配置（包含 LLM 函数、分词器等）
        pipeline_status: 管道状态字典（用于进度报告和取消检查）
        pipeline_status_lock: 管道状态锁（防止并发修改）
        llm_response_cache: LLM 响应缓存（避免重复调用）
        text_chunks_storage: 文本块存储（用于更新缓存列表）

    返回:
        list: [(maybe_nodes, maybe_edges), ...] 每个文本块的提取结果
    """
    # 在开始提取前检查是否被取消
    if pipeline_status is not None and pipeline_status_lock is not None:
        async with pipeline_status_lock:
            if pipeline_status.get("cancellation_requested", False):
                raise PipelineCancelledException(
                    "User cancelled during entity extraction"
                )

    # 获取提取角色的 LLM 函数
    use_llm_func: callable = global_config["role_llm_funcs"]["extract"]
    # 获取最大“拾遗”次数（对模糊内容多次尝试提取）
    entity_extract_max_gleaning = global_config["entity_extract_max_gleaning"]
    # 获取提取输入的最大 token 数（用于控制拾遗调用的输入大小）
    max_extract_input_tokens = get_env_value(
        "MAX_EXTRACT_INPUT_TOKENS",
        DEFAULT_MAX_EXTRACT_INPUT_TOKENS,
        int,
    )
    extract_tokenizer: Tokenizer | None = global_config.get("tokenizer")

    # 检查是否启用 JSON 结构化输出模式
    use_json_extraction = global_config.get("entity_extraction_use_json", False)

    # 将文本块转换为有序列表
    ordered_chunks = list(chunks.items())
    # 获取语言和示例数量参数
    addon_params = global_config.get("addon_params") or {}
    language = global_config.get("_resolved_summary_language")
    if language is None:
        language = addon_params.get("language", DEFAULT_SUMMARY_LANGUAGE)
    # 获取实体提取提示词配置
    prompt_profile = global_config.get("_entity_extraction_prompt_profile")
    if prompt_profile is None:
        # 回退：直接构建 global_config 的调用者（如测试）
        prompt_profile = resolve_entity_extraction_prompt_profile(
            addon_params, use_json_extraction
        )
    entity_types_guidance = prompt_profile["entity_types_guidance"]

    # 获取最大记录数限制
    max_total_records = global_config["entity_extract_max_records"]  # 最大实体+关系总数
    max_entity_records = global_config["entity_extract_max_entities"]  # 最大实体数

    # 根据提取模式构建提示词上下文
    if use_json_extraction:
        # JSON 模式：使用 JSON 专用提示词（无分隔符）
        examples = "\n".join(prompt_profile["entity_extraction_json_examples"])
        context_base = dict(
            entity_types_guidance=entity_types_guidance,
            examples=examples,
            language=language,
            max_total_records=max_total_records,
            max_entity_records=max_entity_records,
        )
    else:
        # 文本模式：使用传统的基于分隔符的提示词
        examples = "\n".join(prompt_profile["entity_extraction_examples"])
        example_context_base = dict(
            tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],  # 元组分隔符
            completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],  # 完成分隔符
            entity_types_guidance=entity_types_guidance,
            language=language,
        )
        # 格式化示例
        examples = examples.format(**example_context_base)

        context_base = dict(
            tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
            completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
            entity_types_guidance=entity_types_guidance,
            examples=examples,
            language=language,
            max_total_records=max_total_records,
            max_entity_records=max_entity_records,
        )

    # 初始化进度计数器
    processed_chunks = 0
    total_chunks = len(ordered_chunks)

    async def _process_single_content(chunk_key_dp: tuple[str, TextChunkSchema]):
        """处理单个文本块：构建提示词 → 调用 LLM → 解析结果

        【工作流程】
        1. 清理文本块内容（移除内部标记）
        2. 构建实体提取提示词（包含示例和待提取文本）
        3. 调用 LLM 获取提取结果
        4. 解析 LLM 响应（JSON 或分隔符格式）
        5. 可选：执行“拾遗”操作（让 LLM 再检查一遍是否遗漏）
        6. 注入多模态实体（图片/表格/公式）

        参数:
            chunk_key_dp: (文本块ID, 文本块数据) 元组

        返回:
            tuple: (maybe_nodes, maybe_edges) 提取的实体和关系
        """
        nonlocal processed_chunks  # 引用外部函数的计数器
        chunk_key = chunk_key_dp[0]   # 文本块 ID
        chunk_dp = chunk_key_dp[1]    # 文本块数据
        # 清理解析器内部标记（如 <cite refid>、<drawing id/path/src>、<equation id>）
        # 存储的文本块内容保持不变，以便查询时引用仍能解析
        content = strip_internal_multimodal_markup_for_extraction(chunk_dp["content"])
        # 获取文件路径（用于日志和引用）
        file_path = chunk_dp.get("file_path", "unknown_source")

        # 构建可选的“章节上下文”块（从文本块的标题面包屑生成）
        # 【作用】帮助 LLM 理解文本块在文档中的位置（如"第1章 > 1.1节"）
        # 标题路径经过 token 预算控制，不会超出 LLM 上下文窗口
        heading_path = _truncate_section_context(
            format_heading_context(chunk_dp),
            extract_tokenizer,
            DEFAULT_MAX_SECTION_CONTEXT_TOKENS,
        )
        # 如果有标题路径，生成章节上下文块；否则为空字符串
        heading_context_block = (
            PROMPTS["entity_extraction_section_context"].format(
                heading_path=heading_path
            )
            if heading_path
            else ""
        )

        # 创建缓存键收集器（用于批量更新文本块的 LLM 缓存列表）
        cache_keys_collector = []

        if use_json_extraction:
            # JSON 模式：使用 JSON 专用提示词，并传递 entity_extraction 标志给 LLM 提供商
            entity_extraction_system_prompt = PROMPTS[
                "entity_extraction_json_system_prompt"
            ].format(**context_base)
            entity_extraction_user_prompt = PROMPTS[
                "entity_extraction_json_user_prompt"
            ].format(
                **{
                    **context_base,
                    "input_text": content,
                    "heading_context_block": heading_context_block,
                }
            )
            entity_continue_extraction_user_prompt = PROMPTS[
                "entity_continue_extraction_json_user_prompt"
            ].format(**context_base)
        else:
            # 文本模式：使用传统的基于分隔符的提示词
            entity_extraction_system_prompt = PROMPTS[
                "entity_extraction_system_prompt"
            ].format(**context_base)
            entity_extraction_user_prompt = PROMPTS[
                "entity_extraction_user_prompt"
            ].format(
                **{
                    **context_base,
                    "input_text": content,
                    "heading_context_block": heading_context_block,
                }
            )
            entity_continue_extraction_user_prompt = PROMPTS[
                "entity_continue_extraction_user_prompt"
            ].format(**{**context_base, "input_text": content})

        # 调用 LLM 进行实体提取（带缓存支持）
        final_result, timestamp = await use_llm_func_with_cache(
            entity_extraction_user_prompt,
            use_llm_func,
            system_prompt=entity_extraction_system_prompt,
            llm_response_cache=llm_response_cache,
            cache_type="extract",
            chunk_id=chunk_key,
            cache_keys_collector=cache_keys_collector,
            response_format=({"type": "json_object"} if use_json_extraction else None),
            llm_cache_identity=get_llm_cache_identity(global_config, "extract"),
        )

        # 将用户提示和 LLM 响应打包为对话历史（用于拾遗操作）
        history = pack_user_ass_to_openai_messages(
            entity_extraction_user_prompt, final_result
        )

        # 使用对应的解析器处理初始提取结果
        if use_json_extraction:
            maybe_nodes, maybe_edges = await _process_json_extraction_result(
                final_result,
                chunk_key,
                timestamp,
                file_path,
            )
        else:
            maybe_nodes, maybe_edges = await _process_extraction_result(
                final_result,
                chunk_key,
                timestamp,
                file_path,
                tuple_delimiter=context_base["tuple_delimiter"],
                completion_delimiter=context_base["completion_delimiter"],
            )

        # 处理额外的“拾遗”结果（当 entity_extract_max_gleaning > 0 时执行 1 次）
        # 【什么是拾遗（Gleaning）？】
        # LLM 第一次提取可能遗漏某些实体/关系，
        # 拾遗操作让 LLM 再看一遍文本，补充遗漏的内容
        run_gleaning = entity_extract_max_gleaning > 0
        if (
            run_gleaning
            and extract_tokenizer is not None
            and max_extract_input_tokens > 0
        ):
            # 拾遗会重放初始提取的对话历史 + 追加“继续”指令
            # 如果初始响应很大，组合后的输入可能超出 token 限制
            # 预检查并跳过，而不是失败
            gleaning_token_count = (
                len(extract_tokenizer.encode(entity_extraction_system_prompt))
                + sum(
                    len(extract_tokenizer.encode(msg.get("content", "") or ""))
                    for msg in history
                )
                + len(extract_tokenizer.encode(entity_continue_extraction_user_prompt))
            )
            if gleaning_token_count > max_extract_input_tokens:
                logger.warning(
                    f"Gleaning stopped for chunk {chunk_key}: "
                    f"Input tokens ({gleaning_token_count}) exceeded limit "
                    f"({max_extract_input_tokens})."
                )
                run_gleaning = False

        if run_gleaning:
            # 执行拾遗调用：将对话历史 + "继续提取"指令发送给 LLM
            glean_result, timestamp = await use_llm_func_with_cache(
                entity_continue_extraction_user_prompt,
                use_llm_func,
                system_prompt=entity_extraction_system_prompt,
                llm_response_cache=llm_response_cache,
                history_messages=history,
                cache_type="extract",
                chunk_id=chunk_key,
                cache_keys_collector=cache_keys_collector,
                response_format=(
                    {"type": "json_object"} if use_json_extraction else None
                ),
                llm_cache_identity=get_llm_cache_identity(global_config, "extract"),
            )

            # 使用对应的解析器处理拾遗结果
            if use_json_extraction:
                glean_nodes, glean_edges = await _process_json_extraction_result(
                    glean_result,
                    chunk_key,
                    timestamp,
                    file_path,
                )
            else:
                glean_nodes, glean_edges = await _process_extraction_result(
                    glean_result,
                    chunk_key,
                    timestamp,
                    file_path,
                    tuple_delimiter=context_base["tuple_delimiter"],
                    completion_delimiter=context_base["completion_delimiter"],
                )

            # 合并拾遗结果 - 比较描述长度，选择更好的版本
            for i, (entity_name, glean_entities) in enumerate(
                glean_nodes.items(), start=1
            ):
                if entity_name in maybe_nodes:
                    # 比较描述长度，保留更详细的版本
                    original_desc_len = len(
                        maybe_nodes[entity_name][0].get("description", "") or ""
                    )
                    glean_desc_len = len(glean_entities[0].get("description", "") or "")

                    if glean_desc_len > original_desc_len:
                        maybe_nodes[entity_name] = list(glean_entities)
                    # 否则保留原始版本
                else:
                    # 拾遗阶段发现的新实体
                    maybe_nodes[entity_name] = list(glean_entities)
                await _cooperative_yield(i, every=8)

            for i, (edge_key, glean_edge_list) in enumerate(
                glean_edges.items(), start=1
            ):
                if edge_key in maybe_edges:
                    # 比较描述长度，保留更详细的版本
                    original_desc_len = len(
                        maybe_edges[edge_key][0].get("description", "") or ""
                    )
                    glean_desc_len = len(
                        glean_edge_list[0].get("description", "") or ""
                    )

                    if glean_desc_len > original_desc_len:
                        maybe_edges[edge_key] = list(glean_edge_list)
                    # 否则保留原始版本
                else:
                    # 拾遗阶段发现的新关系
                    maybe_edges[edge_key] = list(glean_edge_list)
                await _cooperative_yield(i, every=8)

        # 注入多模态实体和关联关系（用于图片/表格/公式文本块）
        # 【多模态实体】当文本块是图片、表格或公式时，
        # 自动创建一个实体节点，并将其与同一文本块中的其他实体建立关联
        sidecar_block = chunk_dp.get("sidecar")
        if isinstance(sidecar_block, dict):
            sidecar_type = sidecar_block.get("type")   # 类型：drawing/table/equation
            sidecar_id = sidecar_block.get("id")       # 唯一标识符
            if (
                sidecar_type in {"drawing", "table", "equation"}
                and isinstance(sidecar_id, str)
                and sidecar_id
            ):
                # 创建多模态实体节点
                mm_entity_name = sidecar_id
                now_ts = int(time.time())
                mm_nodes_list = maybe_nodes.setdefault(mm_entity_name, [])
                mm_nodes_list.append(
                    {
                        "entity_name": mm_entity_name,
                        "entity_type": sidecar_type,
                        # 描述 = 完整的多模态文本块内容
                        "description": chunk_dp.get("content", "") or "",
                        "source_id": chunk_key,
                        "file_path": file_path,
                        "timestamp": now_ts,
                    }
                )
                # 获取标题信息（用于关系描述）
                heading_block = chunk_dp.get("heading")
                heading_label = ""
                if isinstance(heading_block, dict):
                    heading_label = str(heading_block.get("heading") or "").strip()
                # 构建位置描述（当没有标题时省略"in section"部分）
                location = (
                    f"in section {heading_label} of document"
                    if heading_label
                    else "of document"
                )
                # 解析多模态显示名称
                mm_display_name = _parse_mm_display_name(
                    chunk_dp.get("content", "") or "", sidecar_id
                )
                # 为多模态实体与同一文本块中的每个其他实体创建关联关系
                for tgt in list(maybe_nodes.keys()):
                    if tgt == mm_entity_name:
                        continue  # 跳过自己
                    edge_key = (mm_entity_name, tgt)
                    edge_list = maybe_edges.setdefault(edge_key, [])
                    edge_list.append(
                        {
                            "src_id": mm_entity_name,
                            "tgt_id": tgt,
                            "weight": 1.0,
                            "description": (
                                f"{tgt} is associated with {sidecar_type} "
                                f"{mm_display_name} {location} "
                                f'"{file_path}"'
                            ),
                            "keywords": "associated with, contained in",
                            "source_id": chunk_key,
                            "file_path": file_path,
                            "timestamp": now_ts,
                        }
                    )

        # 批量更新文本块的 LLM 缓存列表（记录哪些缓存键与该文本块关联）
        if cache_keys_collector and text_chunks_storage:
            await update_chunk_cache_list(
                chunk_key,
                text_chunks_storage,
                cache_keys_collector,
                "entity_extraction",
            )

        # 更新进度计数器并记录日志
        processed_chunks += 1
        entities_count = len(maybe_nodes)
        relations_count = len(maybe_edges)
        log_message = f"Chunk {processed_chunks} of {total_chunks} extracted {entities_count} Ent + {relations_count} Rel {chunk_key}"
        logger.info(log_message)
        if pipeline_status is not None:
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = log_message
                pipeline_status["history_messages"].append(log_message)

        # 返回提取的节点和边（用于后续的 merge_nodes_and_edges 处理）
        return maybe_nodes, maybe_edges

    # 获取最大异步任务数限制（控制同时处理的文本块数量）
    chunk_max_async = global_config.get("llm_model_max_async", 4)
    semaphore = asyncio.Semaphore(chunk_max_async)

    async def _process_with_semaphore(chunk):
        """带信号量控制的文本块处理包装器"""
        async with semaphore:  # 获取信号量（限制并发数）
            # 处理前检查是否被取消
            if pipeline_status is not None and pipeline_status_lock is not None:
                async with pipeline_status_lock:
                    if pipeline_status.get("cancellation_requested", False):
                        raise PipelineCancelledException(
                            "User cancelled during chunk processing"
                        )

            try:
                result = await _process_single_content(chunk)
                # 在文本块完成之间让出事件循环（确保 API 协程能恢复）
                await asyncio.sleep(0)
                return result
            except Exception as e:
                chunk_id = chunk[0]  # 从 chunk[0] 提取文本块 ID
                prefixed_exception = create_prefixed_exception(e, chunk_id)
                raise prefixed_exception from e

    # 为每个文本块创建异步任务
    tasks = []
    for c in ordered_chunks:
        task = asyncio.create_task(_process_with_semaphore(c))
        tasks.append(task)

    # 等待所有任务完成或遇到第一个异常
    # FIRST_EXCEPTION: 任何一个任务失败就立即返回（而不是等待所有任务）
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)

    # 检查是否有任务抛出异常，并收集所有结果
    first_exception = None
    chunk_results = []

    for task in done:
        try:
            exception = task.exception()  # 检查任务是否抛出异常
            if exception is not None:
                if first_exception is None:
                    first_exception = exception
            else:
                chunk_results.append(task.result())  # 收集成功结果
        except Exception as e:
            if first_exception is None:
                first_exception = e

    # 如果有任务失败，取消所有未完成的任务并抛出第一个异常
    if first_exception is not None:
        # 取消所有未完成的任务
        for pending_task in pending:
            pending_task.cancel()

        # 等待取消完成
        if pending:
            await asyncio.wait(pending)

        # 添加进度前缀到异常消息（方便定位是哪个文本块出错）
        progress_prefix = f"C[{processed_chunks + 1}/{total_chunks}]"

        # 重新抛出带前缀的异常
        prefixed_exception = create_prefixed_exception(first_exception, progress_prefix)
        raise prefixed_exception from first_exception

    # 所有任务成功完成，返回提取结果（用于后续的 merge_nodes_and_edges）
    return chunk_results


# ==================== 知识图谱查询（核心函数） ====================

async def kg_query(
    query: str,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage,
    query_param: QueryParam,
    global_config: dict[str, str],
    hashing_kv: BaseKVStorage | None = None,
    system_prompt: str | None = None,
    chunks_vdb: BaseVectorStorage = None,
) -> QueryResult | None:
    """执行知识图谱查询，返回统一的 QueryResult 对象

    【这是 LightRAG 查询的核心函数】
    工作流程：
    1. 从查询中提取高层关键词和低层关键词
    2. 根据查询模式（local/global/hybrid/mix）构建查询上下文
    3. 将上下文 + 用户问题发送给 LLM 生成答案

    【查询模式说明】
    - local: 局部检索，专注于特定实体的相关信息（使用低层关键词）
    - global: 全局检索，基于社区/摘要的广泛知识检索（使用高层关键词）
    - hybrid: 混合模式，结合 local 和 global
    - mix: 整合 KG 和向量检索（推荐配合重排序使用）

    参数:
        query: 查询字符串（用户的问题）
        knowledge_graph_inst: 知识图谱存储实例
        entities_vdb: 实体向量数据库
        relationships_vdb: 关系向量数据库
        text_chunks_db: 文本块存储
        query_param: 查询参数（包含模式、top_k 等配置）
        global_config: 全局配置
        hashing_kv: 缓存存储（用于缓存关键词提取结果）
        system_prompt: 系统提示词
        chunks_vdb: 文档文本块向量数据库（mix 模式用）

    返回:
        QueryResult | None: 统一的查询结果对象，包含:
            - content: 非流式响应文本内容
            - response_iterator: 流式响应迭代器
            - raw_data: 完整的结构化数据（包含引用和元数据）
            - is_streaming: 是否为流式结果
        如果无法构建相关上下文，返回 None
    """
    # 空查询直接返回失败响应
    if not query:
        return QueryResult(content=PROMPTS["fail_response"])

    # 应用较高优先级（5）用于查询关系的 LLM 函数
    use_model_func = partial(
        global_config["role_llm_funcs"]["query"], _priority=DEFAULT_QUERY_PRIORITY
    )
    # 获取 LLM 缓存标识（用于缓存关键词提取结果）
    llm_cache_identity = get_llm_cache_identity(global_config, "query")

    # 从查询中提取高层关键词和低层关键词
    # 【高层关键词】抽象概念、主题（用于全局检索）
    # 【低层关键词】具体实体、名称（用于局部检索）
    hl_keywords, ll_keywords = await get_keywords_from_query(
        query, query_param, global_config, hashing_kv
    )

    logger.debug(f"High-level keywords: {hl_keywords}")
    logger.debug(f"Low-level  keywords: {ll_keywords}")

    # 处理空关键词的情况
    if ll_keywords == [] and query_param.mode in ["local", "hybrid", "mix"]:
        logger.warning("low_level_keywords is empty")
    if hl_keywords == [] and query_param.mode in ["global", "hybrid", "mix"]:
        logger.warning("high_level_keywords is empty")
    # 如果两种关键词都为空
    if hl_keywords == [] and ll_keywords == []:
        if len(query) < 50:
            # 查询较短时，强制使用原始查询作为低层关键词
            logger.warning(f"Forced low_level_keywords to origin query: {query}")
            ll_keywords = [query]
        else:
            # 查询较长且无法提取关键词，返回失败
            return QueryResult(content=PROMPTS["fail_response"])

    # 将关键词列表转换为字符串
    ll_keywords_str = ", ".join(ll_keywords) if ll_keywords else ""
    hl_keywords_str = ", ".join(hl_keywords) if hl_keywords else ""

    # 构建查询上下文（统一接口）
    context_result = await _build_query_context(
        query,
        ll_keywords_str,
        hl_keywords_str,
        knowledge_graph_inst,
        entities_vdb,
        relationships_vdb,
        text_chunks_db,
        query_param,
        chunks_vdb,
    )

    # 如果无法构建上下文，返回 None
    if context_result is None:
        logger.info("[kg_query] No query context could be built; returning no-result.")
        return None

    # 根据查询参数返回不同内容
    if query_param.only_need_context and not query_param.only_need_prompt:
        # 只需要上下文（用于 aquery_data）
        return QueryResult(
            content=context_result.context, raw_data=context_result.raw_data
        )

    user_prompt = f"\n\n{query_param.user_prompt}" if query_param.user_prompt else "n/a"
    response_type = (
        query_param.response_type
        if query_param.response_type
        else "Multiple Paragraphs"
    )

    # 构建系统提示词（将上下文 + 用户指令组装为完整的提示词）
    sys_prompt_temp = system_prompt if system_prompt else PROMPTS["rag_response"]
    sys_prompt = sys_prompt_temp.format(
        response_type=response_type,
        user_prompt=user_prompt,
        context_data=context_result.context,
    )

    user_query = query

    # 如果只需要提示词（用于调试），直接返回
    if query_param.only_need_prompt:
        prompt_content = "\n\n".join([sys_prompt, "---User Query---", user_query])
        return QueryResult(content=prompt_content, raw_data=context_result.raw_data)

    # 调用 LLM 生成答案
    tokenizer: Tokenizer = global_config["tokenizer"]
    len_of_prompts = len(tokenizer.encode(query + sys_prompt))
    logger.debug(
        f"[kg_query] Sending to LLM: {len_of_prompts:,} tokens (Query: {len(tokenizer.encode(query))}, System: {len(tokenizer.encode(sys_prompt))})"
    )

    # 处理缓存（避免重复调用 LLM）
    args_hash = compute_args_hash(
        query_param.mode,
        query,
        query_param.response_type,
        query_param.top_k,
        query_param.chunk_top_k,
        query_param.max_entity_tokens,
        query_param.max_relation_tokens,
        query_param.max_total_tokens,
        hl_keywords_str,
        ll_keywords_str,
        query_param.user_prompt or "",
        query_param.enable_rerank,
        global_config.get("enable_content_headings", False),
        "\n<llm_identity>\n",
        serialize_llm_cache_identity(llm_cache_identity),
    )

    cached_result = await handle_cache(
        hashing_kv, args_hash, user_query, query_param.mode, cache_type="query"
    )

    if cached_result is not None:
        cached_response, _ = cached_result  # 提取内容，忽略时间戳
        logger.info(
            " == LLM cache == Query cache hit, using cached response as query result"
        )
        response = cached_response  # 使用缓存的响应
    else:
        # 缓存未命中，调用 LLM 生成答案
        response = await use_model_func(
            user_query,
            system_prompt=sys_prompt,
            history_messages=query_param.conversation_history,
            enable_cot=True,
            stream=query_param.stream,
        )

        if hashing_kv and hashing_kv.global_config.get("enable_llm_cache"):
            queryparam_dict = {
                "mode": query_param.mode,
                "response_type": query_param.response_type,
                "top_k": query_param.top_k,
                "chunk_top_k": query_param.chunk_top_k,
                "max_entity_tokens": query_param.max_entity_tokens,
                "max_relation_tokens": query_param.max_relation_tokens,
                "max_total_tokens": query_param.max_total_tokens,
                "hl_keywords": hl_keywords_str,
                "ll_keywords": ll_keywords_str,
                "user_prompt": query_param.user_prompt or "",
                "enable_rerank": query_param.enable_rerank,
                "enable_content_headings": global_config.get(
                    "enable_content_headings", False
                ),
            }
            await save_to_cache(
                hashing_kv,
                CacheData(
                    args_hash=args_hash,
                    content=response,
                    prompt=query,
                    mode=query_param.mode,
                    cache_type="query",
                    queryparam=queryparam_dict,
                ),
            )

    # 根据实际响应类型返回统一结果
    if isinstance(response, str):
        # 非流式响应（字符串）- 清理可能残留的元数据
        if len(response) > len(sys_prompt):
            response = (
                response.replace(sys_prompt, "")
                .replace("user", "")
                .replace("model", "")
                .replace(query, "")
                .replace("<system>", "")
                .replace("</system>", "")
                .strip()
            )

        return QueryResult(content=response, raw_data=context_result.raw_data)
    else:
        # 流式响应（AsyncIterator）
        return QueryResult(
            response_iterator=response,
            raw_data=context_result.raw_data,
            is_streaming=True,
        )


# ==================== 关键词提取和查询辅助函数 ====================

async def get_keywords_from_query(
    query: str,
    query_param: QueryParam,
    global_config: dict[str, str],
    hashing_kv: BaseKVStorage | None = None,
) -> tuple[list[str], list[str]]:
    """获取查询的高层关键词和低层关键词

    【工作原理】
    1. 先检查查询参数中是否已预定义关键词
    2. 如果没有，使用 LLM 从查询文本中提取关键词

    【关键词类型】
    - 高层关键词（hl_keywords）：抽象概念、主题（用于全局检索）
    - 低层关键词（ll_keywords）：具体实体、名称（用于局部检索）

    参数:
        query: 用户查询文本
        query_param: 查询参数（可能包含预定义关键词）
        global_config: 全局配置字典
        hashing_kv: 可选的缓存存储

    返回:
        tuple: (高层关键词列表, 低层关键词列表)
    """
    # 检查是否已提供预定义关键词（用户可以直接指定）
    if query_param.hl_keywords or query_param.ll_keywords:
        return query_param.hl_keywords, query_param.ll_keywords

    # 使用 LLM 从查询文本中提取关键词
    hl_keywords, ll_keywords = await extract_keywords_only(
        query, query_param, global_config, hashing_kv
    )
    return hl_keywords, ll_keywords


def _normalize_keyword_list(raw_values: Any, field_name: str) -> list[str]:
    """将关键词负载规范化为干净的字符串列表

    【处理逻辑】
    - 如果是字符串（如 LLM 返回的 CSV），按换行/逗号/分号分割
    - 如果是列表，逐项清理（去除空白、过滤空值）
    - 多词短语中合法包含的逗号不会被拆分

    参数:
        raw_values: 原始关键词数据（可能是字符串或列表）
        field_name: 字段名称（用于日志）

    返回:
        list[str]: 清理后的关键词列表
    """

    if raw_values is None:
        return []  # 空值返回空列表

    # 如果是字符串，按换行/逗号/分号分割为列表
    if isinstance(raw_values, str):
        raw_values = [
            part.strip()
            for part in re.split(r"[\n,;]+", raw_values)
            if part and part.strip()
        ]

    # 如果不是列表，记录警告并返回空
    if not isinstance(raw_values, list):
        logger.warning(
            "Keyword extraction field '%s' is not a list: %r",
            field_name,
            raw_values,
        )
        return []

    # 逐项清理：去除空白、过滤非字符串元素
    normalized: list[str] = []
    for idx, value in enumerate(raw_values):
        if isinstance(value, str):
            cleaned = value.strip()
            if cleaned:
                normalized.append(cleaned)
            continue

        logger.warning(
            "Keyword extraction field '%s' contains non-string element at index %d: %r",
            field_name,
            idx,
            value,
        )

    return normalized


# 正则表达式：匹配 Markdown 代码围栏（```json ... ``` 或 ``` ... ```）
_CODE_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL
)


def _strip_markdown_code_fence(text: str) -> str:
    """去除 Markdown 代码围栏（```json ... ``` 或 ``` ... ```）

    【为什么需要这个？】
    LLM 训练数据中 JSON 输出通常被包裹在代码块中，
    所以即使明确要求不要，LLM 也经常用代码围栏包裹响应。
    在这里去除可以避免依赖 json_repair 及其警告日志。
    """
    match = _CODE_FENCE_PATTERN.match(text)
    return match.group(1) if match else text  # 如果匹配，返回围栏内容；否则返回原文


def _parse_keywords_payload(result: Any) -> tuple[bool, list[str], list[str]]:
    """解析关键词提取响应（处理不同提供商的异构输出）

    【支持的输入格式】
    - Pydantic 模型（有 model_dump 方法）
    - 字典（dict）
    - JSON 字符串（可能需要修复）

    返回:
        tuple: (是否解析成功, 高层关键词, 低层关键词)
    """

    payload: Any  # 解析后的负载数据

    if result is None:
        return False, [], []  # 空结果

    # 尝试不同的输入格式转换为字典
    if hasattr(result, "model_dump") and callable(result.model_dump):
        # Pydantic 模型：调用 model_dump() 转换为字典
        payload = result.model_dump()
    elif isinstance(result, dict):
        # 已经是字典，直接使用
        payload = result
    elif isinstance(result, str):
        # 字符串：需要解析 JSON
        cleaned_result = remove_think_tags(result)  # 移除思维链标签
        unfenced_result = _strip_markdown_code_fence(cleaned_result)  # 去除代码围栏
        if unfenced_result is not cleaned_result:
            logger.debug(
                "Stripped markdown code fence from keyword extraction response"
            )
            cleaned_result = unfenced_result
        try:
            payload = json.loads(cleaned_result)  # 尝试标准 JSON 解析
        except json.JSONDecodeError as strict_error:
            try:
                # 标准解析失败，尝试修复 JSON
                payload = json_repair.loads(cleaned_result)
                logger.warning(
                    "Keyword extraction response required JSON repair: %s; response: %r",
                    strict_error,
                    cleaned_result[:500],
                )
            except Exception as repair_error:
                logger.error(
                    "JSON parsing error: %s; repair failed: %s; response: %r",
                    strict_error,
                    repair_error,
                    cleaned_result[:500],
                )
                return False, [], []
    else:
        logger.error(
            "Unsupported keyword extraction response type: %s",
            type(result).__name__,
        )
        return False, [], []

    # 确保负载是字典类型
    if not isinstance(payload, dict):
        logger.error(
            "Keyword extraction payload is not a JSON object: %s",
            type(payload).__name__,
        )
        return False, [], []

    # 提取并规范化关键词列表
    hl_keywords = _normalize_keyword_list(
        payload.get("high_level_keywords"), "high_level_keywords"
    )
    ll_keywords = _normalize_keyword_list(
        payload.get("low_level_keywords"), "low_level_keywords"
    )
    return True, hl_keywords, ll_keywords


async def extract_keywords_only(
    text: str,
    param: QueryParam,
    global_config: dict[str, str],
    hashing_kv: BaseKVStorage | None = None,
) -> tuple[list[str], list[str]]:
    """仅从给定文本中提取关键词（不构建 RAG 上下文，不生成答案）

    【工作流程】
    1. 构建关键词提取提示词（包含示例）
    2. 检查缓存（避免重复调用 LLM）
    3. 调用 LLM 提取关键词（要求 JSON 格式输出）
    4. 解析并规范化结果
    5. 缓存结果

    参数:
        text: 要提取关键词的文本
        param: 查询参数
        global_config: 全局配置
        hashing_kv: 缓存存储

    返回:
        tuple: (高层关键词列表, 低层关键词列表)
    """

    # 1. 构建示例（帮助 LLM 理解期望的输出格式）
    examples = "\n".join(PROMPTS["keywords_extraction_examples"])

    # 获取语言配置
    addon_params = global_config.get("addon_params") or {}
    language = global_config.get("_resolved_summary_language")
    if language is None:
        language = addon_params.get("language", DEFAULT_SUMMARY_LANGUAGE)

    # 2. 检查缓存（避免重复调用 LLM）
    llm_cache_identity = get_llm_cache_identity(global_config, "keyword")
    args_hash = compute_args_hash(
        param.mode,
        text,
        language,
        "\n<llm_identity>\n",
        serialize_llm_cache_identity(llm_cache_identity),
    )
    cached_result = await handle_cache(
        hashing_kv, args_hash, text, param.mode, cache_type="keywords"
    )
    if cached_result is not None:
        cached_response, _ = cached_result  # 提取内容，忽略时间戳
        is_valid_payload, hl_keywords, ll_keywords = _parse_keywords_payload(
            cached_response
        )
        if is_valid_payload:
            return hl_keywords, ll_keywords  # 缓存命中，直接返回
        else:
            logger.warning(
                "Invalid cache format for keywords, proceeding with extraction"
            )

    # 3. 构建关键词提取提示词
    kw_prompt = PROMPTS["keywords_extraction"].format(
        query=text,
        examples=examples,
        language=language,
    )

    # 记录提示词 token 数（用于调试）
    tokenizer: Tokenizer = global_config["tokenizer"]
    len_of_prompts = len(tokenizer.encode(kw_prompt))
    logger.debug(
        f"[extract_keywords] Sending to LLM: {len_of_prompts:,} tokens (Prompt: {len_of_prompts})"
    )

    # 4. 调用 LLM 提取关键词（要求 JSON 格式输出）
    use_model_func = partial(
        global_config["role_llm_funcs"]["keyword"], _priority=DEFAULT_QUERY_PRIORITY
    )

    result = await use_model_func(kw_prompt, response_format={"type": "json_object"})

    # 5. 解析 LLM 响应（容错处理不同提供商的输出格式）
    _, hl_keywords, ll_keywords = _parse_keywords_payload(result)

    # 6. 缓存提取结果
    if hl_keywords or ll_keywords:
        cache_data = {
            "high_level_keywords": hl_keywords,
            "low_level_keywords": ll_keywords,
        }
        if hashing_kv and hashing_kv.global_config.get("enable_llm_cache"):
            # 保存到缓存（包含查询参数以便后续失效判断）
            queryparam_dict = {
                "mode": param.mode,
                "response_type": param.response_type,
                "top_k": param.top_k,
                "chunk_top_k": param.chunk_top_k,
                "max_entity_tokens": param.max_entity_tokens,
                "max_relation_tokens": param.max_relation_tokens,
                "max_total_tokens": param.max_total_tokens,
                "user_prompt": param.user_prompt or "",
                "enable_rerank": param.enable_rerank,
            }
            await save_to_cache(
                hashing_kv,
                CacheData(
                    args_hash=args_hash,
                    content=json.dumps(cache_data),
                    prompt=text,
                    mode=param.mode,
                    cache_type="keywords",
                    queryparam=queryparam_dict,
                ),
            )

    return hl_keywords, ll_keywords


async def _get_vector_context(
    query: str,
    chunks_vdb: BaseVectorStorage,
    query_param: QueryParam,
    query_embedding: list[float] = None,
) -> list[dict]:
    """从向量数据库检索文本块（不进行重排序或截断）

    【工作原理】
    将查询文本转换为向量，然后在向量数据库中搜索最相似的文本块。
    重排序和截断将在后续的统一处理中完成。

    参数:
        query: 查询字符串
        chunks_vdb: 文档文本块向量数据库
        query_param: 查询参数（包含 chunk_top_k 和 ids）
        query_embedding: 可选的预计算查询嵌入（避免重复嵌入调用）

    返回:
        list[dict]: 带元数据的文本块列表
    """
    try:
        # 使用 chunk_top_k（如果指定），否则回退到 top_k
        search_top_k = query_param.chunk_top_k or query_param.top_k
        cosine_threshold = chunks_vdb.cosine_better_than_threshold  # 余弦相似度阈值

        # 执行向量搜索
        results = await chunks_vdb.query(
            query, top_k=search_top_k, query_embedding=query_embedding
        )
        if not results:
            logger.info(
                f"Naive query: 0 chunks (chunk_top_k:{search_top_k} cosine:{cosine_threshold})"
            )
            return []

        # 过滤并构建带元数据的文本块列表
        valid_chunks = []
        for result in results:
            if "content" in result:
                chunk_with_metadata = {
                    "content": result["content"],           # 文本块内容
                    "created_at": result.get("created_at", None),  # 创建时间
                    "file_path": result.get("file_path", "unknown_source"),  # 来源文件
                    "source_type": "vector",  # 标记来源类型为向量搜索
                    "chunk_id": result.get("id"),  # 文本块 ID（用于去重）
                }
                valid_chunks.append(chunk_with_metadata)

        logger.info(
            f"Naive query: {len(valid_chunks)} chunks (chunk_top_k:{search_top_k} cosine:{cosine_threshold})"
        )
        return valid_chunks

    except Exception as e:
        logger.error(f"Error in _get_vector_context: {e}")
        return []


async def _perform_kg_search(
    query: str,
    ll_keywords: str,
    hl_keywords: str,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage,
    query_param: QueryParam,
    chunks_vdb: BaseVectorStorage = None,
) -> dict[str, Any]:
    """纯搜索逻辑：检索原始实体、关系和向量文本块

    【注意】不进行 token 截断或格式化 - 只返回原始搜索结果。
    截断和格式化在 _build_query_context 中完成。

    【搜索策略】
    - local 模式：使用低层关键词搜索实体向量库
    - global 模式：使用高层关键词搜索关系向量库
    - hybrid 模式：同时执行 local + global
    - mix 模式：hybrid + 纯向量搜索

    参数:
        query: 查询字符串
        ll_keywords: 低层关键词（用于局部检索）
        hl_keywords: 高层关键词（用于全局检索）
        knowledge_graph_inst: 知识图谱存储
        entities_vdb: 实体向量数据库
        relationships_vdb: 关系向量数据库
        text_chunks_db: 文本块存储
        query_param: 查询参数
        chunks_vdb: 文本块向量数据库（mix 模式用）

    返回:
        dict: 包含所有搜索结果的字典
    """

    # 初始化结果容器
    local_entities = []    # 局部检索的实体
    local_relations = []   # 局部检索的关系
    global_entities = []   # 全局检索的实体
    global_relations = []  # 全局检索的关系
    vector_chunks = []     # 向量搜索的文本块
    chunk_tracking = {}    # 文本块跟踪信息

    # 跟踪文本块来源和元数据（用于最终日志）
    chunk_tracking = {}  # chunk_id -> {来源, 频率, 顺序}

    # 预计算嵌入向量（批量调用避免多次 API 往返）
    # 只嵌入当前检索分支实际需要的文本：
    #   - query        → 用于 _get_vector_context（文本块向量库）
    #   - ll_keywords  → 用于 _get_node_data（实体向量库）local/hybrid/mix
    #   - hl_keywords  → 用于 _get_edge_data（关系向量库）global/hybrid/mix
    kg_chunk_pick_method = text_chunks_db.global_config.get(
        "kg_chunk_pick_method", DEFAULT_KG_CHUNK_PICK_METHOD
    )

    actual_embedding_func = text_chunks_db.embedding_func  # 嵌入函数
    query_embedding = None   # 查询嵌入
    ll_embedding = None      # 低层关键词嵌入
    hl_embedding = None      # 高层关键词嵌入

    mode = query_param.mode
    # 判断是否需要低层/高层嵌入
    need_ll = mode in ("local", "hybrid", "mix") and bool(ll_keywords)
    need_hl = mode in ("global", "hybrid", "mix") and bool(hl_keywords)

    if actual_embedding_func:
        texts_to_embed: list[str] = []   # 待嵌入的文本列表
        text_purposes: list[str] = []    # 每个文本的用途标记

        # 根据模式收集需要嵌入的文本
        if query and (kg_chunk_pick_method == "VECTOR" or chunks_vdb):
            texts_to_embed.append(query)
            text_purposes.append("query")

        if need_ll:
            texts_to_embed.append(ll_keywords)
            text_purposes.append("ll")

        if need_hl:
            texts_to_embed.append(hl_keywords)
            text_purposes.append("hl")

        # 批量嵌入（一次 API 调用完成所有嵌入）
        if texts_to_embed:
            try:
                all_embeddings = await actual_embedding_func(
                    texts_to_embed, context="query", _priority=DEFAULT_QUERY_PRIORITY
                )
                # 将嵌入结果分配到对应的变量
                for i, purpose in enumerate(text_purposes):
                    if purpose == "query":
                        query_embedding = all_embeddings[i]
                    elif purpose == "ll":
                        ll_embedding = all_embeddings[i]
                    elif purpose == "hl":
                        hl_embedding = all_embeddings[i]
                logger.debug(
                    "Pre-computed %d embeddings in single batch (purposes: %s)",
                    len(texts_to_embed),
                    ", ".join(text_purposes),
                )
            except Exception as e:
                logger.warning(f"Failed to batch pre-compute embeddings: {e}")

    # 根据查询模式执行不同的搜索策略
    if query_param.mode == "local" and len(ll_keywords) > 0:
        # local 模式：使用低层关键词搜索实体
        local_entities, local_relations = await _get_node_data(
            ll_keywords,
            knowledge_graph_inst,
            entities_vdb,
            query_param,
            query_embedding=ll_embedding,
        )

    elif query_param.mode == "global" and len(hl_keywords) > 0:
        # global 模式：使用高层关键词搜索关系
        global_relations, global_entities = await _get_edge_data(
            hl_keywords,
            knowledge_graph_inst,
            relationships_vdb,
            query_param,
            query_embedding=hl_embedding,
        )

    else:  # hybrid 或 mix 模式：同时执行 local + global
        if len(ll_keywords) > 0:
            local_entities, local_relations = await _get_node_data(
                ll_keywords,
                knowledge_graph_inst,
                entities_vdb,
                query_param,
                query_embedding=ll_embedding,
            )
        if len(hl_keywords) > 0:
            global_relations, global_entities = await _get_edge_data(
                hl_keywords,
                knowledge_graph_inst,
                relationships_vdb,
                query_param,
                query_embedding=hl_embedding,
            )

        # mix 模式额外执行纯向量搜索
        if query_param.mode == "mix" and chunks_vdb:
            vector_chunks = await _get_vector_context(
                query,
                chunks_vdb,
                query_param,
                query_embedding,
            )
            # Track vector chunks with source metadata
            for i, chunk in enumerate(vector_chunks):
                chunk_id = chunk.get("chunk_id") or chunk.get("id")
                if chunk_id:
                    chunk_tracking[chunk_id] = {
                        "source": "C",
                        "frequency": 1,  # Vector chunks always have frequency 1
                        "order": i + 1,  # 1-based order in vector search results
                    }
                else:
                    logger.warning(f"Vector chunk missing chunk_id: {chunk}")

    # Round-robin merge entities
    final_entities = []
    seen_entities = set()
    max_len = max(len(local_entities), len(global_entities))
    for i in range(max_len):
        # First from local
        if i < len(local_entities):
            entity = local_entities[i]
            entity_name = entity.get("entity_name")
            if entity_name and entity_name not in seen_entities:
                final_entities.append(entity)
                seen_entities.add(entity_name)

        # Then from global
        if i < len(global_entities):
            entity = global_entities[i]
            entity_name = entity.get("entity_name")
            if entity_name and entity_name not in seen_entities:
                final_entities.append(entity)
                seen_entities.add(entity_name)

    # Round-robin merge relations
    final_relations = []
    seen_relations = set()
    max_len = max(len(local_relations), len(global_relations))
    for i in range(max_len):
        # First from local
        if i < len(local_relations):
            relation = local_relations[i]
            # Build relation unique identifier
            if "src_tgt" in relation:
                rel_key = tuple(sorted(relation["src_tgt"]))
            else:
                rel_key = tuple(
                    sorted([relation.get("src_id"), relation.get("tgt_id")])
                )

            if rel_key not in seen_relations:
                final_relations.append(relation)
                seen_relations.add(rel_key)

        # Then from global
        if i < len(global_relations):
            relation = global_relations[i]
            # Build relation unique identifier
            if "src_tgt" in relation:
                rel_key = tuple(sorted(relation["src_tgt"]))
            else:
                rel_key = tuple(
                    sorted([relation.get("src_id"), relation.get("tgt_id")])
                )

            if rel_key not in seen_relations:
                final_relations.append(relation)
                seen_relations.add(rel_key)

    logger.info(
        f"Raw search results: {len(final_entities)} entities, {len(final_relations)} relations, {len(vector_chunks)} vector chunks"
    )

    return {
        "final_entities": final_entities,
        "final_relations": final_relations,
        "vector_chunks": vector_chunks,
        "chunk_tracking": chunk_tracking,
        "query_embedding": query_embedding,
    }


async def _apply_token_truncation(
    search_result: dict[str, Any],
    query_param: QueryParam,
    global_config: dict[str, str],
) -> dict[str, Any]:
    """对实体和关系应用基于 token 的截断（提高 LLM 效率）

    【为什么需要截断？】
    搜索结果可能包含大量实体和关系，如果全部发送给 LLM，
    可能超出其上下文窗口。截断确保只保留最重要的信息。

    参数:
        search_result: 搜索结果字典
        query_param: 查询参数（包含 token 限制）
        global_config: 全局配置

    返回:
        dict: 截断后的结果
    """
    tokenizer = global_config.get("tokenizer")
    if not tokenizer:
        logger.warning("No tokenizer found, skipping truncation")
        return {
            "entities_context": [],
            "relations_context": [],
            "filtered_entities": search_result["final_entities"],
            "filtered_relations": search_result["final_relations"],
            "entity_id_to_original": {},
            "relation_id_to_original": {},
        }

    # Get token limits from query_param with fallbacks
    max_entity_tokens = getattr(
        query_param,
        "max_entity_tokens",
        global_config.get("max_entity_tokens", DEFAULT_MAX_ENTITY_TOKENS),
    )
    max_relation_tokens = getattr(
        query_param,
        "max_relation_tokens",
        global_config.get("max_relation_tokens", DEFAULT_MAX_RELATION_TOKENS),
    )

    final_entities = search_result["final_entities"]
    final_relations = search_result["final_relations"]

    # Create mappings from entity/relation identifiers to original data
    entity_id_to_original = {}
    relation_id_to_original = {}

    # Generate entities context for truncation
    entities_context = []
    for i, entity in enumerate(final_entities):
        entity_name = entity["entity_name"]
        created_at = entity.get("created_at", "UNKNOWN")
        if isinstance(created_at, (int, float)):
            created_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(created_at))

        # Store mapping from entity name to original data
        entity_id_to_original[entity_name] = entity

        entities_context.append(
            {
                "entity": entity_name,
                "type": entity.get("entity_type", "UNKNOWN"),
                "description": entity.get("description", "UNKNOWN"),
                "created_at": created_at,
                "file_path": entity.get("file_path", "unknown_source"),
            }
        )

    # Generate relations context for truncation
    relations_context = []
    for i, relation in enumerate(final_relations):
        created_at = relation.get("created_at", "UNKNOWN")
        if isinstance(created_at, (int, float)):
            created_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(created_at))

        # Handle different relation data formats
        if "src_tgt" in relation:
            entity1, entity2 = relation["src_tgt"]
        else:
            entity1, entity2 = relation.get("src_id"), relation.get("tgt_id")

        # Store mapping from relation pair to original data
        relation_key = (entity1, entity2)
        relation_id_to_original[relation_key] = relation

        relations_context.append(
            {
                "entity1": entity1,
                "entity2": entity2,
                "description": relation.get("description", "UNKNOWN"),
                "created_at": created_at,
                "file_path": relation.get("file_path", "unknown_source"),
            }
        )

    logger.debug(
        f"Before truncation: {len(entities_context)} entities, {len(relations_context)} relations"
    )

    # Apply token-based truncation
    if entities_context:
        # Remove file_path and created_at for token calculation
        entities_context_for_truncation = []
        for entity in entities_context:
            entity_copy = entity.copy()
            entity_copy.pop("file_path", None)
            entity_copy.pop("created_at", None)
            entities_context_for_truncation.append(entity_copy)

        entities_context = truncate_list_by_token_size(
            entities_context_for_truncation,
            key=lambda x: "\n".join(
                json.dumps(item, ensure_ascii=False) for item in [x]
            ),
            max_token_size=max_entity_tokens,
            tokenizer=tokenizer,
        )

    if relations_context:
        # Remove file_path and created_at for token calculation
        relations_context_for_truncation = []
        for relation in relations_context:
            relation_copy = relation.copy()
            relation_copy.pop("file_path", None)
            relation_copy.pop("created_at", None)
            relations_context_for_truncation.append(relation_copy)

        relations_context = truncate_list_by_token_size(
            relations_context_for_truncation,
            key=lambda x: "\n".join(
                json.dumps(item, ensure_ascii=False) for item in [x]
            ),
            max_token_size=max_relation_tokens,
            tokenizer=tokenizer,
        )

    logger.info(
        f"After truncation: {len(entities_context)} entities, {len(relations_context)} relations"
    )

    # Create filtered original data based on truncated context
    filtered_entities = []
    filtered_entity_id_to_original = {}
    if entities_context:
        final_entity_names = {e["entity"] for e in entities_context}
        seen_nodes = set()
        for entity in final_entities:
            name = entity.get("entity_name")
            if name in final_entity_names and name not in seen_nodes:
                filtered_entities.append(entity)
                filtered_entity_id_to_original[name] = entity
                seen_nodes.add(name)

    filtered_relations = []
    filtered_relation_id_to_original = {}
    if relations_context:
        final_relation_pairs = {(r["entity1"], r["entity2"]) for r in relations_context}
        seen_edges = set()
        for relation in final_relations:
            src, tgt = relation.get("src_id"), relation.get("tgt_id")
            if src is None or tgt is None:
                src, tgt = relation.get("src_tgt", (None, None))

            pair = (src, tgt)
            if pair in final_relation_pairs and pair not in seen_edges:
                filtered_relations.append(relation)
                filtered_relation_id_to_original[pair] = relation
                seen_edges.add(pair)

    return {
        "entities_context": entities_context,
        "relations_context": relations_context,
        "filtered_entities": filtered_entities,
        "filtered_relations": filtered_relations,
        "entity_id_to_original": filtered_entity_id_to_original,
        "relation_id_to_original": filtered_relation_id_to_original,
    }


async def _attach_content_headings(
    chunks: list[dict], text_chunks_db: BaseKVStorage | None
) -> None:
    """为文本块回填 content_headings 字段（就地修改）

    【为什么需要回填？】
    向量搜索返回的文本块不包含标题信息（向量库不存储它），
    所以需要从 text_chunks 存储中查找并附加父级标题路径。
    只有实际有父级标题的文本块才会获得该字段。

    参数:
        chunks: 文本块列表（就地修改）
        text_chunks_db: 文本块存储
    """
    if not text_chunks_db or not chunks:
        return
    tokenizer = text_chunks_db.global_config.get("tokenizer")
    chunk_ids = [c.get("chunk_id") for c in chunks]
    chunk_data_list = await text_chunks_db.get_by_ids(chunk_ids)
    for chunk, data in zip(chunks, chunk_data_list):
        if not isinstance(data, dict):
            continue
        headings = _truncate_section_context(
            format_parent_headings(data),
            tokenizer,
            DEFAULT_MAX_SECTION_CONTEXT_TOKENS,
        )
        if headings:
            chunk["content_headings"] = headings


async def _merge_all_chunks(
    filtered_entities: list[dict],
    filtered_relations: list[dict],
    vector_chunks: list[dict],
    query: str = "",
    knowledge_graph_inst: BaseGraphStorage = None,
    text_chunks_db: BaseKVStorage = None,
    query_param: QueryParam = None,
    chunks_vdb: BaseVectorStorage = None,
    chunk_tracking: dict = None,
    query_embedding: list[float] = None,
) -> list[dict]:
    """合并来自不同来源的文本块：向量文本块 + 实体文本块 + 关系文本块

    【三个来源】
    1. vector_chunks: 纯向量搜索找到的文本块（mix 模式）
    2. entity_chunks: 从实体关联找的文本块
    3. relation_chunks: 从关系关联找的文本块

    参数:
        filtered_entities: 截断后的实体列表
        filtered_relations: 截断后的关系列表
        vector_chunks: 向量搜索的文本块
        query: 查询字符串
        knowledge_graph_inst: 知识图谱存储
        text_chunks_db: 文本块存储
        query_param: 查询参数
        chunks_vdb: 文本块向量数据库
        chunk_tracking: 文本块跟踪信息
        query_embedding: 查询嵌入向量

    返回:
        list[dict]: 合并后的文本块列表
    """
    if chunk_tracking is None:
        chunk_tracking = {}

    # Get chunks from entities
    entity_chunks = []
    if filtered_entities and text_chunks_db:
        entity_chunks = await _find_related_text_unit_from_entities(
            filtered_entities,
            query_param,
            text_chunks_db,
            knowledge_graph_inst,
            query,
            chunks_vdb,
            chunk_tracking=chunk_tracking,
            query_embedding=query_embedding,
        )

    # Get chunks from relations
    relation_chunks = []
    if filtered_relations and text_chunks_db:
        relation_chunks = await _find_related_text_unit_from_relations(
            filtered_relations,
            query_param,
            text_chunks_db,
            entity_chunks,  # For deduplication
            query,
            chunks_vdb,
            chunk_tracking=chunk_tracking,
            query_embedding=query_embedding,
        )

    # Round-robin merge chunks from different sources with deduplication
    merged_chunks = []
    seen_chunk_ids = set()
    max_len = max(len(vector_chunks), len(entity_chunks), len(relation_chunks))
    origin_len = len(vector_chunks) + len(entity_chunks) + len(relation_chunks)

    for i in range(max_len):
        # Add from vector chunks first (Naive mode)
        if i < len(vector_chunks):
            chunk = vector_chunks[i]
            chunk_id = chunk.get("chunk_id") or chunk.get("id")
            if chunk_id and chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk_id)
                merged_chunks.append(
                    {
                        "content": chunk["content"],
                        "file_path": chunk.get("file_path", "unknown_source"),
                        "chunk_id": chunk_id,
                    }
                )

        # Add from entity chunks (Local mode)
        if i < len(entity_chunks):
            chunk = entity_chunks[i]
            chunk_id = chunk.get("chunk_id") or chunk.get("id")
            if chunk_id and chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk_id)
                merged_chunks.append(
                    {
                        "content": chunk["content"],
                        "file_path": chunk.get("file_path", "unknown_source"),
                        "chunk_id": chunk_id,
                    }
                )

        # Add from relation chunks (Global mode)
        if i < len(relation_chunks):
            chunk = relation_chunks[i]
            chunk_id = chunk.get("chunk_id") or chunk.get("id")
            if chunk_id and chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk_id)
                merged_chunks.append(
                    {
                        "content": chunk["content"],
                        "file_path": chunk.get("file_path", "unknown_source"),
                        "chunk_id": chunk_id,
                    }
                )

    logger.info(
        f"Round-robin merged chunks: {origin_len} -> {len(merged_chunks)} (deduplicated {origin_len - len(merged_chunks)})"
    )

    # Backfill heading path before token truncation so it counts toward the budget
    if text_chunks_db and text_chunks_db.global_config.get(
        "enable_content_headings", False
    ):
        await _attach_content_headings(merged_chunks, text_chunks_db)

    return merged_chunks


async def _build_context_str(
    entities_context: list[dict],
    relations_context: list[dict],
    merged_chunks: list[dict],
    query: str,
    query_param: QueryParam,
    global_config: dict[str, str],
    chunk_tracking: dict = None,
    entity_id_to_original: dict = None,
    relation_id_to_original: dict = None,
) -> tuple[str, dict[str, Any]]:
    """
    Build the final LLM context string with token processing.
    This includes dynamic token calculation and final chunk truncation.
    """
    tokenizer = global_config.get("tokenizer")
    if not tokenizer:
        logger.error("Missing tokenizer, cannot build LLM context")
        # Return empty raw data structure when no tokenizer
        empty_raw_data = convert_to_user_format(
            [],
            [],
            [],
            [],
            query_param.mode,
        )
        empty_raw_data["status"] = "failure"
        empty_raw_data["message"] = "Missing tokenizer, cannot build LLM context."
        return "", empty_raw_data

    # Get token limits
    max_total_tokens = getattr(
        query_param,
        "max_total_tokens",
        global_config.get("max_total_tokens", DEFAULT_MAX_TOTAL_TOKENS),
    )

    # Get the system prompt template from PROMPTS or global_config
    sys_prompt_template = global_config.get(
        "system_prompt_template", PROMPTS["rag_response"]
    )

    kg_context_template = PROMPTS["kg_query_context"]
    user_prompt = query_param.user_prompt if query_param.user_prompt else ""
    response_type = (
        query_param.response_type
        if query_param.response_type
        else "Multiple Paragraphs"
    )

    entities_str = "\n".join(
        json.dumps(entity, ensure_ascii=False) for entity in entities_context
    )
    relations_str = "\n".join(
        json.dumps(relation, ensure_ascii=False) for relation in relations_context
    )

    # Calculate preliminary kg context tokens
    pre_kg_context = kg_context_template.format(
        entities_str=entities_str,
        relations_str=relations_str,
        text_chunks_str="",
        reference_list_str="",
    )
    kg_context_tokens = len(tokenizer.encode(pre_kg_context))

    # Calculate preliminary system prompt tokens
    pre_sys_prompt = sys_prompt_template.format(
        context_data="",  # Empty for overhead calculation
        response_type=response_type,
        user_prompt=user_prompt,
    )
    sys_prompt_tokens = len(tokenizer.encode(pre_sys_prompt))

    # Calculate available tokens for text chunks
    query_tokens = len(tokenizer.encode(query))
    buffer_tokens = 200  # reserved for reference list and safety buffer
    available_chunk_tokens = max_total_tokens - (
        sys_prompt_tokens + kg_context_tokens + query_tokens + buffer_tokens
    )

    logger.debug(
        f"Token allocation - Total: {max_total_tokens}, SysPrompt: {sys_prompt_tokens}, Query: {query_tokens}, KG: {kg_context_tokens}, Buffer: {buffer_tokens}, Available for chunks: {available_chunk_tokens}"
    )

    # Apply token truncation to chunks using the dynamic limit
    truncated_chunks = await process_chunks_unified(
        query=query,
        unique_chunks=merged_chunks,
        query_param=query_param,
        global_config=global_config,
        source_type=query_param.mode,
        chunk_token_limit=available_chunk_tokens,  # Pass dynamic limit
    )

    # Generate reference list from truncated chunks using the new common function
    reference_list, truncated_chunks = generate_reference_list_from_chunks(
        truncated_chunks
    )

    # Rebuild chunks_context with truncated chunks
    # The actual tokens may be slightly less than available_chunk_tokens due to deduplication logic
    chunks_context = []
    for i, chunk in enumerate(truncated_chunks):
        entry = {
            "reference_id": chunk["reference_id"],
            "content": chunk["content"],
        }
        if chunk.get("content_headings"):
            entry["content_headings"] = chunk["content_headings"]
        chunks_context.append(entry)

    text_units_str = "\n".join(
        json.dumps(text_unit, ensure_ascii=False) for text_unit in chunks_context
    )
    reference_list_str = "\n".join(
        f"[{ref['reference_id']}] {ref['file_path']}"
        for ref in reference_list
        if ref["reference_id"]
    )

    logger.info(
        f"Final context: {len(entities_context)} entities, {len(relations_context)} relations, {len(chunks_context)} chunks"
    )

    # not necessary to use LLM to generate a response
    if not entities_context and not relations_context and not chunks_context:
        # Return empty raw data structure when no entities/relations
        empty_raw_data = convert_to_user_format(
            [],
            [],
            [],
            [],
            query_param.mode,
        )
        empty_raw_data["status"] = "failure"
        empty_raw_data["message"] = "Query returned empty dataset."
        return "", empty_raw_data

    # output chunks tracking infomations
    # format: <source><frequency>/<order> (e.g., E5/2 R2/1 C1/1)
    if truncated_chunks and chunk_tracking:
        chunk_tracking_log = []
        for chunk in truncated_chunks:
            chunk_id = chunk.get("chunk_id")
            if chunk_id and chunk_id in chunk_tracking:
                tracking_info = chunk_tracking[chunk_id]
                source = tracking_info["source"]
                frequency = tracking_info["frequency"]
                order = tracking_info["order"]
                chunk_tracking_log.append(f"{source}{frequency}/{order}")
            else:
                chunk_tracking_log.append("?0/0")

        if chunk_tracking_log:
            logger.info(f"Final chunks S+F/O: {' '.join(chunk_tracking_log)}")

    result = kg_context_template.format(
        entities_str=entities_str,
        relations_str=relations_str,
        text_chunks_str=text_units_str,
        reference_list_str=reference_list_str,
    )

    # Always return both context and complete data structure (unified approach)
    logger.debug(
        f"[_build_context_str] Converting to user format: {len(entities_context)} entities, {len(relations_context)} relations, {len(truncated_chunks)} chunks"
    )
    final_data = convert_to_user_format(
        entities_context,
        relations_context,
        truncated_chunks,
        reference_list,
        query_param.mode,
        entity_id_to_original,
        relation_id_to_original,
    )
    final_data_payload = final_data.get("data", {})
    logger.debug(
        f"[_build_context_str] Final data after conversion: {len(final_data_payload.get('entities', []))} entities, {len(final_data_payload.get('relationships', []))} relationships, {len(final_data_payload.get('chunks', []))} chunks"
    )
    return result, final_data


# Now let's update the old _build_query_context to use the new architecture
async def _build_query_context(
    query: str,
    ll_keywords: str,
    hl_keywords: str,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage,
    query_param: QueryParam,
    chunks_vdb: BaseVectorStorage = None,
) -> QueryContextResult | None:
    """主查询上下文构建函数（使用 4 阶段架构）

    【四阶段流程】
    1. 搜索（Search）：从知识图谱和向量库检索实体/关系/文本块
    2. 截断（Truncate）：按 token 限制截断实体和关系
    3. 合并文本块（Merge chunks）：合并来自不同来源的文本块
    4. 构建 LLM 上下文（Build context）：将所有信息组装为 LLM 可理解的格式

    参数:
        query: 查询字符串
        ll_keywords: 低层关键词
        hl_keywords: 高层关键词
        knowledge_graph_inst: 知识图谱存储
        entities_vdb: 实体向量数据库
        relationships_vdb: 关系向量数据库
        text_chunks_db: 文本块存储
        query_param: 查询参数
        chunks_vdb: 文本块向量数据库

    返回:
        QueryContextResult | None: 包含上下文和原始数据的统一结果
    """

    if not query:
        logger.warning("Query is empty, skipping context building")
        return None

    # Stage 1: Pure search
    search_result = await _perform_kg_search(
        query,
        ll_keywords,
        hl_keywords,
        knowledge_graph_inst,
        entities_vdb,
        relationships_vdb,
        text_chunks_db,
        query_param,
        chunks_vdb,
    )

    if not search_result["final_entities"] and not search_result["final_relations"]:
        if query_param.mode != "mix":
            return None
        else:
            if not search_result["chunk_tracking"]:
                return None

    # Stage 2: Apply token truncation for LLM efficiency
    truncation_result = await _apply_token_truncation(
        search_result,
        query_param,
        text_chunks_db.global_config,
    )

    # Stage 3: Merge chunks using filtered entities/relations
    merged_chunks = await _merge_all_chunks(
        filtered_entities=truncation_result["filtered_entities"],
        filtered_relations=truncation_result["filtered_relations"],
        vector_chunks=search_result["vector_chunks"],
        query=query,
        knowledge_graph_inst=knowledge_graph_inst,
        text_chunks_db=text_chunks_db,
        query_param=query_param,
        chunks_vdb=chunks_vdb,
        chunk_tracking=search_result["chunk_tracking"],
        query_embedding=search_result["query_embedding"],
    )

    if (
        not merged_chunks
        and not truncation_result["entities_context"]
        and not truncation_result["relations_context"]
    ):
        return None

    # Stage 4: Build final LLM context with dynamic token processing
    # _build_context_str now always returns tuple[str, dict]
    context, raw_data = await _build_context_str(
        entities_context=truncation_result["entities_context"],
        relations_context=truncation_result["relations_context"],
        merged_chunks=merged_chunks,
        query=query,
        query_param=query_param,
        global_config=text_chunks_db.global_config,
        chunk_tracking=search_result["chunk_tracking"],
        entity_id_to_original=truncation_result["entity_id_to_original"],
        relation_id_to_original=truncation_result["relation_id_to_original"],
    )

    # Convert keywords strings to lists and add complete metadata to raw_data
    hl_keywords_list = hl_keywords.split(", ") if hl_keywords else []
    ll_keywords_list = ll_keywords.split(", ") if ll_keywords else []

    # Add complete metadata to raw_data (preserve existing metadata including query_mode)
    if "metadata" not in raw_data:
        raw_data["metadata"] = {}

    # Update keywords while preserving existing metadata
    raw_data["metadata"]["keywords"] = {
        "high_level": hl_keywords_list,
        "low_level": ll_keywords_list,
    }
    raw_data["metadata"]["processing_info"] = {
        "total_entities_found": len(search_result.get("final_entities", [])),
        "total_relations_found": len(search_result.get("final_relations", [])),
        "entities_after_truncation": len(
            truncation_result.get("filtered_entities", [])
        ),
        "relations_after_truncation": len(
            truncation_result.get("filtered_relations", [])
        ),
        "merged_chunks_count": len(merged_chunks),
        "final_chunks_count": len(raw_data.get("data", {}).get("chunks", [])),
    }

    logger.debug(
        f"[_build_query_context] Context length: {len(context) if context else 0}"
    )
    logger.debug(
        f"[_build_query_context] Raw data entities: {len(raw_data.get('data', {}).get('entities', []))}, relationships: {len(raw_data.get('data', {}).get('relationships', []))}, chunks: {len(raw_data.get('data', {}).get('chunks', []))}"
    )

    return QueryContextResult(context=context, raw_data=raw_data)


async def _get_node_data(
    query: str,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    query_param: QueryParam,
    query_embedding=None,
):
    """获取节点数据（local 模式的核心搜索函数）

    【工作流程】
    1. 在实体向量库中搜索与查询最相似的实体
    2. 从知识图谱中获取这些实体的详细数据
    3. 查找与这些实体相关的关系

    参数:
        query: 查询字符串（低层关键词）
        knowledge_graph_inst: 知识图谱存储
        entities_vdb: 实体向量数据库
        query_param: 查询参数
        query_embedding: 预计算的查询嵌入

    返回:
        tuple: (实体数据列表, 关系数据列表)
    """
    logger.info(
        f"Query nodes: {query} (top_k:{query_param.top_k}, cosine:{entities_vdb.cosine_better_than_threshold})"
    )

    results = await entities_vdb.query(
        query, top_k=query_param.top_k, query_embedding=query_embedding
    )

    if not len(results):
        return [], []

    # Extract all entity IDs from your results list
    node_ids = [r["entity_name"] for r in results]

    # Call the batch node retrieval and degree functions concurrently.
    nodes_dict, degrees_dict = await asyncio.gather(
        knowledge_graph_inst.get_nodes_batch(node_ids),
        knowledge_graph_inst.node_degrees_batch(node_ids),
    )

    # Now, if you need the node data and degree in order:
    node_datas = [nodes_dict.get(nid) for nid in node_ids]
    node_degrees = [degrees_dict.get(nid, 0) for nid in node_ids]

    if not all([n is not None for n in node_datas]):
        logger.warning("Some nodes are missing, maybe the storage is damaged")

    node_datas = [
        {
            **n,
            "entity_name": k["entity_name"],
            "rank": d,
            "created_at": k.get("created_at"),
        }
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]

    use_relations = await _find_most_related_edges_from_entities(
        node_datas,
        query_param,
        knowledge_graph_inst,
    )

    logger.info(
        f"Local query: {len(node_datas)} entites, {len(use_relations)} relations"
    )

    # Entities are sorted by cosine similarity
    # Relations are sorted by rank + weight
    return node_datas, use_relations


async def _find_most_related_edges_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    knowledge_graph_inst: BaseGraphStorage,
):
    """从实体出发查找最相关的关系（边）

    【工作原理】
    对于每个找到的实体，查找与其相连的所有关系，
    然后按权重和度数排序，返回最相关的关系。

    参数:
        node_datas: 实体数据列表
        query_param: 查询参数
        knowledge_graph_inst: 知识图谱存储

    返回:
        list: 排序后的关系数据列表
    """
    node_names = [dp["entity_name"] for dp in node_datas]
    batch_edges_dict = await knowledge_graph_inst.get_nodes_edges_batch(node_names)

    all_edges = []
    seen = set()

    for node_name in node_names:
        this_edges = batch_edges_dict.get(node_name, [])
        for e in this_edges:
            sorted_edge = tuple(sorted(e))
            if sorted_edge not in seen:
                seen.add(sorted_edge)
                all_edges.append(sorted_edge)

    # Prepare edge pairs in two forms:
    # For the batch edge properties function, use dicts.
    edge_pairs_dicts = [{"src": e[0], "tgt": e[1]} for e in all_edges]
    # For edge degrees, use tuples.
    edge_pairs_tuples = list(all_edges)  # all_edges is already a list of tuples

    # Call the batched functions concurrently.
    edge_data_dict, edge_degrees_dict = await asyncio.gather(
        knowledge_graph_inst.get_edges_batch(edge_pairs_dicts),
        knowledge_graph_inst.edge_degrees_batch(edge_pairs_tuples),
    )

    # Reconstruct edge_datas list in the same order as the deduplicated results.
    all_edges_data = []
    for pair in all_edges:
        edge_props = edge_data_dict.get(pair)
        if edge_props is not None:
            if "weight" not in edge_props:
                logger.warning(
                    f"Edge {pair} missing 'weight' attribute, using default value 1.0"
                )
                edge_props["weight"] = 1.0

            combined = {
                "src_tgt": pair,
                "rank": edge_degrees_dict.get(pair, 0),
                **edge_props,
            }
            all_edges_data.append(combined)

    all_edges_data = sorted(
        all_edges_data, key=lambda x: (x["rank"], x["weight"]), reverse=True
    )

    return all_edges_data


async def _find_related_text_unit_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    text_chunks_db: BaseKVStorage,
    knowledge_graph_inst: BaseGraphStorage,
    query: str = None,
    chunks_vdb: BaseVectorStorage = None,
    chunk_tracking: dict = None,
    query_embedding=None,
):
    """从实体出发查找相关的文本块

    【工作原理】
    每个实体都关联了它被提取时所在的文本块（source_id），
    本函数收集这些文本块并按相关性排序。

    参数:
        node_datas: 实体数据列表
        query_param: 查询参数
        text_chunks_db: 文本块存储
        knowledge_graph_inst: 知识图谱存储
        query: 查询字符串
        chunks_vdb: 文本块向量数据库
        chunk_tracking: 文本块跟踪信息
        query_embedding: 查询嵌入向量

    返回:
        list[dict]: 相关文本块列表

    【文本块选择策略】
    1. WEIGHT: 基于文本块出现次数的线性梯度加权轮询
    2. VECTOR: 基于嵌入余弦相似度的向量选择
    """
    logger.debug(f"Finding text chunks from {len(node_datas)} entities")

    if not node_datas:
        return []

    # Step 1: Collect all text chunks for each entity
    entities_with_chunks = []
    for entity in node_datas:
        if entity.get("source_id"):
            chunks = split_string_by_multi_markers(
                entity["source_id"], [GRAPH_FIELD_SEP]
            )
            if chunks:
                entities_with_chunks.append(
                    {
                        "entity_name": entity["entity_name"],
                        "chunks": chunks,
                        "entity_data": entity,
                    }
                )

    if not entities_with_chunks:
        logger.warning("No entities with text chunks found")
        return []

    kg_chunk_pick_method = text_chunks_db.global_config.get(
        "kg_chunk_pick_method", DEFAULT_KG_CHUNK_PICK_METHOD
    )
    max_related_chunks = text_chunks_db.global_config.get(
        "related_chunk_number", DEFAULT_RELATED_CHUNK_NUMBER
    )

    # Step 2: Count chunk occurrences and deduplicate (keep chunks from earlier positioned entities)
    chunk_occurrence_count = {}
    for entity_info in entities_with_chunks:
        deduplicated_chunks = []
        for chunk_id in entity_info["chunks"]:
            chunk_occurrence_count[chunk_id] = (
                chunk_occurrence_count.get(chunk_id, 0) + 1
            )

            # If this is the first occurrence (count == 1), keep it; otherwise skip (duplicate from later position)
            if chunk_occurrence_count[chunk_id] == 1:
                deduplicated_chunks.append(chunk_id)
            # count > 1 means this chunk appeared in an earlier entity, so skip it

        # Update entity's chunks to deduplicated chunks
        entity_info["chunks"] = deduplicated_chunks

    # Step 3: Sort chunks for each entity by occurrence count (higher count = higher priority)
    total_entity_chunks = 0
    for entity_info in entities_with_chunks:
        sorted_chunks = sorted(
            entity_info["chunks"],
            key=lambda chunk_id: chunk_occurrence_count.get(chunk_id, 0),
            reverse=True,
        )
        entity_info["sorted_chunks"] = sorted_chunks
        total_entity_chunks += len(sorted_chunks)

    selected_chunk_ids = []  # Initialize to avoid UnboundLocalError

    # Step 4: Apply the selected chunk selection algorithm
    # Pick by vector similarity:
    #     The order of text chunks aligns with the naive retrieval's destination.
    #     When reranking is disabled, the text chunks delivered to the LLM tend to favor naive retrieval.
    if kg_chunk_pick_method == "VECTOR" and query and chunks_vdb:
        num_of_chunks = int(max_related_chunks * len(entities_with_chunks) / 2)

        # Get embedding function from global config
        actual_embedding_func = text_chunks_db.embedding_func
        if not actual_embedding_func:
            logger.warning("No embedding function found, falling back to WEIGHT method")
            kg_chunk_pick_method = "WEIGHT"
        else:
            try:
                selected_chunk_ids = await pick_by_vector_similarity(
                    query=query,
                    text_chunks_storage=text_chunks_db,
                    chunks_vdb=chunks_vdb,
                    num_of_chunks=num_of_chunks,
                    entity_info=entities_with_chunks,
                    embedding_func=actual_embedding_func,
                    query_embedding=query_embedding,
                )

                if selected_chunk_ids == []:
                    kg_chunk_pick_method = "WEIGHT"
                    logger.warning(
                        "No entity-related chunks selected by vector similarity, falling back to WEIGHT method"
                    )
                else:
                    logger.info(
                        f"Selecting {len(selected_chunk_ids)} from {total_entity_chunks} entity-related chunks by vector similarity"
                    )

            except Exception as e:
                logger.error(
                    f"Error in vector similarity sorting: {e}, falling back to WEIGHT method"
                )
                kg_chunk_pick_method = "WEIGHT"

    if kg_chunk_pick_method == "WEIGHT":
        # Pick by entity and chunk weight:
        #     When reranking is disabled, delivered more solely KG related chunks to the LLM
        selected_chunk_ids = pick_by_weighted_polling(
            entities_with_chunks, max_related_chunks, min_related_chunks=1
        )

        logger.info(
            f"Selecting {len(selected_chunk_ids)} from {total_entity_chunks} entity-related chunks by weighted polling"
        )

    if not selected_chunk_ids:
        return []

    # Step 5: Batch retrieve chunk data
    unique_chunk_ids = list(
        dict.fromkeys(selected_chunk_ids)
    )  # Remove duplicates while preserving order
    chunk_data_list = await text_chunks_db.get_by_ids(unique_chunk_ids)

    # Step 6: Build result chunks with valid data and update chunk tracking
    result_chunks = []
    for i, (chunk_id, chunk_data) in enumerate(zip(unique_chunk_ids, chunk_data_list)):
        if chunk_data is not None and "content" in chunk_data:
            chunk_data_copy = chunk_data.copy()
            chunk_data_copy["source_type"] = "entity"
            chunk_data_copy["chunk_id"] = chunk_id  # Add chunk_id for deduplication
            result_chunks.append(chunk_data_copy)

            # Update chunk tracking if provided
            if chunk_tracking is not None:
                chunk_tracking[chunk_id] = {
                    "source": "E",
                    "frequency": chunk_occurrence_count.get(chunk_id, 1),
                    "order": i + 1,  # 1-based order in final entity-related results
                }

    return result_chunks


async def _get_edge_data(
    keywords,
    knowledge_graph_inst: BaseGraphStorage,
    relationships_vdb: BaseVectorStorage,
    query_param: QueryParam,
    query_embedding=None,
):
    """获取关系数据（global 模式的核心搜索函数）

    【工作流程】
    1. 在关系向量库中搜索与查询最相似的关系
    2. 从知识图谱中获取这些关系的详细数据
    3. 查找与这些关系相关的实体

    参数:
        keywords: 高层关键词
        knowledge_graph_inst: 知识图谱存储
        relationships_vdb: 关系向量数据库
        query_param: 查询参数
        query_embedding: 预计算的查询嵌入

    返回:
        tuple: (关系数据列表, 实体数据列表)
    """
    logger.info(
        f"Query edges: {keywords} (top_k:{query_param.top_k}, cosine:{relationships_vdb.cosine_better_than_threshold})"
    )

    results = await relationships_vdb.query(
        keywords, top_k=query_param.top_k, query_embedding=query_embedding
    )

    if not len(results):
        return [], []

    # Prepare edge pairs in two forms:
    # For the batch edge properties function, use dicts.
    edge_pairs_dicts = [{"src": r["src_id"], "tgt": r["tgt_id"]} for r in results]
    edge_data_dict = await knowledge_graph_inst.get_edges_batch(edge_pairs_dicts)

    # Reconstruct edge_datas list in the same order as results.
    edge_datas = []
    for k in results:
        pair = (k["src_id"], k["tgt_id"])
        edge_props = edge_data_dict.get(pair)
        if edge_props is not None:
            if "weight" not in edge_props:
                logger.warning(
                    f"Edge {pair} missing 'weight' attribute, using default value 1.0"
                )
                edge_props["weight"] = 1.0

            # Keep edge data without rank, maintain vector search order
            combined = {
                "src_id": k["src_id"],
                "tgt_id": k["tgt_id"],
                "created_at": k.get("created_at", None),
                **edge_props,
            }
            edge_datas.append(combined)

    # Relations maintain vector search order (sorted by similarity)

    use_entities = await _find_most_related_entities_from_relationships(
        edge_datas,
        query_param,
        knowledge_graph_inst,
    )

    logger.info(
        f"Global query: {len(use_entities)} entites, {len(edge_datas)} relations"
    )

    return edge_datas, use_entities


async def _find_most_related_entities_from_relationships(
    edge_datas: list[dict],
    query_param: QueryParam,
    knowledge_graph_inst: BaseGraphStorage,
):
    """从关系出发查找最相关的实体

    【工作原理】
    对于每个找到的关系，获取其两端的实体，
    然后按度数排序，返回最相关的实体。

    参数:
        edge_datas: 关系数据列表
        query_param: 查询参数
        knowledge_graph_inst: 知识图谱存储

    返回:
        list: 排序后的实体数据列表
    """
    entity_names = []
    seen = set()

    for e in edge_datas:
        if e["src_id"] not in seen:
            entity_names.append(e["src_id"])
            seen.add(e["src_id"])
        if e["tgt_id"] not in seen:
            entity_names.append(e["tgt_id"])
            seen.add(e["tgt_id"])

    # Only get nodes data, no need for node degrees
    nodes_dict = await knowledge_graph_inst.get_nodes_batch(entity_names)

    # Rebuild the list in the same order as entity_names
    node_datas = []
    for entity_name in entity_names:
        node = nodes_dict.get(entity_name)
        if node is None:
            logger.warning(f"Node '{entity_name}' not found in batch retrieval.")
            continue
        # Combine the node data with the entity name, no rank needed
        combined = {**node, "entity_name": entity_name}
        node_datas.append(combined)

    return node_datas


async def _find_related_text_unit_from_relations(
    edge_datas: list[dict],
    query_param: QueryParam,
    text_chunks_db: BaseKVStorage,
    entity_chunks: list[dict] = None,
    query: str = None,
    chunks_vdb: BaseVectorStorage = None,
    chunk_tracking: dict = None,
    query_embedding=None,
):
    """从关系出发查找相关的文本块

    【工作原理】
    每个关系都关联了它被提取时所在的文本块（source_id），
    本函数收集这些文本块并按相关性排序。

    【文本块选择策略】
    1. WEIGHT: 基于文本块出现次数的线性梯度加权轮询
    2. VECTOR: 基于嵌入余弦相似度的向量选择

    参数:
        edge_datas: 关系数据列表
        query_param: 查询参数
        text_chunks_db: 文本块存储
        entity_chunks: 实体文本块（用于去重）
        query: 查询字符串
        chunks_vdb: 文本块向量数据库
        chunk_tracking: 文本块跟踪信息
        query_embedding: 查询嵌入向量

    返回:
        list[dict]: 相关文本块列表
    """
    logger.debug(f"Finding text chunks from {len(edge_datas)} relations")

    if not edge_datas:
        return []

    # Step 1: Collect all text chunks for each relationship
    relations_with_chunks = []
    for relation in edge_datas:
        if relation.get("source_id"):
            chunks = split_string_by_multi_markers(
                relation["source_id"], [GRAPH_FIELD_SEP]
            )
            if chunks:
                # Build relation identifier
                if "src_tgt" in relation:
                    rel_key = tuple(sorted(relation["src_tgt"]))
                else:
                    rel_key = tuple(
                        sorted([relation.get("src_id"), relation.get("tgt_id")])
                    )

                relations_with_chunks.append(
                    {
                        "relation_key": rel_key,
                        "chunks": chunks,
                        "relation_data": relation,
                    }
                )

    if not relations_with_chunks:
        logger.warning("No relation-related chunks found")
        return []

    kg_chunk_pick_method = text_chunks_db.global_config.get(
        "kg_chunk_pick_method", DEFAULT_KG_CHUNK_PICK_METHOD
    )
    max_related_chunks = text_chunks_db.global_config.get(
        "related_chunk_number", DEFAULT_RELATED_CHUNK_NUMBER
    )

    # Step 2: Count chunk occurrences and deduplicate (keep chunks from earlier positioned relationships)
    # Also remove duplicates with entity_chunks

    # Extract chunk IDs from entity_chunks for deduplication
    entity_chunk_ids = set()
    if entity_chunks:
        for chunk in entity_chunks:
            chunk_id = chunk.get("chunk_id")
            if chunk_id:
                entity_chunk_ids.add(chunk_id)

    chunk_occurrence_count = {}
    # Track unique chunk_ids that have been removed to avoid double counting
    removed_entity_chunk_ids = set()

    for relation_info in relations_with_chunks:
        deduplicated_chunks = []
        for chunk_id in relation_info["chunks"]:
            # Skip chunks that already exist in entity_chunks
            if chunk_id in entity_chunk_ids:
                # Only count each unique chunk_id once
                removed_entity_chunk_ids.add(chunk_id)
                continue

            chunk_occurrence_count[chunk_id] = (
                chunk_occurrence_count.get(chunk_id, 0) + 1
            )

            # If this is the first occurrence (count == 1), keep it; otherwise skip (duplicate from later position)
            if chunk_occurrence_count[chunk_id] == 1:
                deduplicated_chunks.append(chunk_id)
            # count > 1 means this chunk appeared in an earlier relationship, so skip it

        # Update relationship's chunks to deduplicated chunks
        relation_info["chunks"] = deduplicated_chunks

    # Check if any relations still have chunks after deduplication
    relations_with_chunks = [
        relation_info
        for relation_info in relations_with_chunks
        if relation_info["chunks"]
    ]

    if not relations_with_chunks:
        logger.info(
            f"Find no additional relations-related chunks from {len(edge_datas)} relations"
        )
        return []

    # Step 3: Sort chunks for each relationship by occurrence count (higher count = higher priority)
    total_relation_chunks = 0
    for relation_info in relations_with_chunks:
        sorted_chunks = sorted(
            relation_info["chunks"],
            key=lambda chunk_id: chunk_occurrence_count.get(chunk_id, 0),
            reverse=True,
        )
        relation_info["sorted_chunks"] = sorted_chunks
        total_relation_chunks += len(sorted_chunks)

    logger.info(
        f"Find {total_relation_chunks} additional chunks in {len(relations_with_chunks)} relations (deduplicated {len(removed_entity_chunk_ids)})"
    )

    # Step 4: Apply the selected chunk selection algorithm
    selected_chunk_ids = []  # Initialize to avoid UnboundLocalError

    if kg_chunk_pick_method == "VECTOR" and query and chunks_vdb:
        num_of_chunks = int(max_related_chunks * len(relations_with_chunks) / 2)

        # Get embedding function from global config
        actual_embedding_func = text_chunks_db.embedding_func
        if not actual_embedding_func:
            logger.warning("No embedding function found, falling back to WEIGHT method")
            kg_chunk_pick_method = "WEIGHT"
        else:
            try:
                selected_chunk_ids = await pick_by_vector_similarity(
                    query=query,
                    text_chunks_storage=text_chunks_db,
                    chunks_vdb=chunks_vdb,
                    num_of_chunks=num_of_chunks,
                    entity_info=relations_with_chunks,
                    embedding_func=actual_embedding_func,
                    query_embedding=query_embedding,
                )

                if selected_chunk_ids == []:
                    kg_chunk_pick_method = "WEIGHT"
                    logger.warning(
                        "No relation-related chunks selected by vector similarity, falling back to WEIGHT method"
                    )
                else:
                    logger.info(
                        f"Selecting {len(selected_chunk_ids)} from {total_relation_chunks} relation-related chunks by vector similarity"
                    )

            except Exception as e:
                logger.error(
                    f"Error in vector similarity sorting: {e}, falling back to WEIGHT method"
                )
                kg_chunk_pick_method = "WEIGHT"

    if kg_chunk_pick_method == "WEIGHT":
        # Apply linear gradient weighted polling algorithm
        selected_chunk_ids = pick_by_weighted_polling(
            relations_with_chunks, max_related_chunks, min_related_chunks=1
        )

        logger.info(
            f"Selecting {len(selected_chunk_ids)} from {total_relation_chunks} relation-related chunks by weighted polling"
        )

    logger.debug(
        f"KG related chunks: {len(entity_chunks)} from entitys, {len(selected_chunk_ids)} from relations"
    )

    if not selected_chunk_ids:
        return []

    # Step 5: Batch retrieve chunk data
    unique_chunk_ids = list(
        dict.fromkeys(selected_chunk_ids)
    )  # Remove duplicates while preserving order
    chunk_data_list = await text_chunks_db.get_by_ids(unique_chunk_ids)

    # Step 6: Build result chunks with valid data and update chunk tracking
    result_chunks = []
    for i, (chunk_id, chunk_data) in enumerate(zip(unique_chunk_ids, chunk_data_list)):
        if chunk_data is not None and "content" in chunk_data:
            chunk_data_copy = chunk_data.copy()
            chunk_data_copy["source_type"] = "relationship"
            chunk_data_copy["chunk_id"] = chunk_id  # Add chunk_id for deduplication
            result_chunks.append(chunk_data_copy)

            # Update chunk tracking if provided
            if chunk_tracking is not None:
                chunk_tracking[chunk_id] = {
                    "source": "R",
                    "frequency": chunk_occurrence_count.get(chunk_id, 1),
                    "order": i + 1,  # 1-based order in final relation-related results
                }

    return result_chunks


@overload
async def naive_query(
    query: str,
    chunks_vdb: BaseVectorStorage,
    query_param: QueryParam,
    global_config: dict[str, str],
    hashing_kv: BaseKVStorage | None = None,
    system_prompt: str | None = None,
    text_chunks_db: BaseKVStorage | None = None,
    return_raw_data: Literal[True] = True,
) -> dict[str, Any]: ...


@overload
async def naive_query(
    query: str,
    chunks_vdb: BaseVectorStorage,
    query_param: QueryParam,
    global_config: dict[str, str],
    hashing_kv: BaseKVStorage | None = None,
    system_prompt: str | None = None,
    text_chunks_db: BaseKVStorage | None = None,
    return_raw_data: Literal[False] = False,
) -> str | AsyncIterator[str]: ...


# ==================== 纯向量查询（naive 模式） ====================

async def naive_query(
    query: str,
    chunks_vdb: BaseVectorStorage,
    query_param: QueryParam,
    global_config: dict[str, str],
    hashing_kv: BaseKVStorage | None = None,
    system_prompt: str | None = None,
    text_chunks_db: BaseKVStorage | None = None,
) -> QueryResult | None:
    """执行纯向量查询（naive 模式），返回统一的 QueryResult 对象

    【什么是 naive 模式？】
    与 kg_query 不同，naive 模式不使用知识图谱，
    而是直接通过向量相似度搜索找到相关文本块，
    然后将这些文本块作为上下文发送给 LLM 生成答案。
    这类似于传统的 RAG（检索增强生成）方法。

    【工作流程】
    1. 向量搜索：找到与查询最相似的文本块
    2. Token 截断：确保上下文不超过 LLM 窗口
    3. 构建提示词：将文本块 + 用户问题组装为提示词
    4. 调用 LLM：生成最终答案

    参数:
        query: 查询字符串
        chunks_vdb: 文档文本块向量数据库
        query_param: 查询参数
        global_config: 全局配置
        hashing_kv: 缓存存储
        system_prompt: 系统提示词
        text_chunks_db: 文本块存储（用于标题回填）

    返回:
        QueryResult | None: 统一的查询结果对象，包含:
            - content: 非流式响应文本内容
            - response_iterator: 流式响应迭代器
            - raw_data: 完整的结构化数据（包含引用和元数据）
            - is_streaming: 是否为流式结果
        如果没有检索到相关文本块，返回 None
    """

    # 空查询直接返回失败响应
    if not query:
        return QueryResult(content=PROMPTS["fail_response"])

    # 应用较高优先级（5）用于查询关系的 LLM 函数
    use_model_func = partial(
        global_config["role_llm_funcs"]["query"], _priority=DEFAULT_QUERY_PRIORITY
    )
    # 获取 LLM 缓存标识
    llm_cache_identity = get_llm_cache_identity(global_config, "query")

    # 获取分词器（用于计算 token 数）
    tokenizer: Tokenizer = global_config["tokenizer"]
    if not tokenizer:
        logger.error("Tokenizer not found in global configuration.")
        return QueryResult(content=PROMPTS["fail_response"])

    # 步骤 1：向量搜索 - 找到与查询最相似的文本块
    chunks = await _get_vector_context(query, chunks_vdb, query_param, None)

    if chunks is None or len(chunks) == 0:
        logger.info(
            "[naive_query] No relevant document chunks found; returning no-result."
        )
        return None  # 没有找到相关文本块

    # 如果启用了内容标题，回填标题路径（计入 token 预算）
    if global_config.get("enable_content_headings", False):
        await _attach_content_headings(chunks, text_chunks_db)

    # 步骤 2：计算动态 token 限制
    max_total_tokens = getattr(
        query_param,
        "max_total_tokens",
        global_config.get("max_total_tokens", DEFAULT_MAX_TOTAL_TOKENS),
    )

    # 计算系统提示词模板的 token 数（不包含实际内容）
    user_prompt = f"\n\n{query_param.user_prompt}" if query_param.user_prompt else "n/a"
    response_type = (
        query_param.response_type
        if query_param.response_type
        else "Multiple Paragraphs"
    )

    # 使用提供的系统提示词或默认提示词
    sys_prompt_template = (
        system_prompt if system_prompt else PROMPTS["naive_rag_response"]
    )

    # 用空内容创建初步系统提示词（用于计算开销）
    pre_sys_prompt = sys_prompt_template.format(
        response_type=response_type,
        user_prompt=user_prompt,
        content_data="",  # 空内容用于计算开销
    )

    # 计算可用于文本块的 token 数
    sys_prompt_tokens = len(tokenizer.encode(pre_sys_prompt))  # 系统提示词 token
    query_tokens = len(tokenizer.encode(query))                # 查询 token
    buffer_tokens = 200  # 预留引用列表和安全缓冲
    available_chunk_tokens = max_total_tokens - (
        sys_prompt_tokens + query_tokens + buffer_tokens
    )

    logger.debug(
        f"Naive query token allocation - Total: {max_total_tokens}, SysPrompt: {sys_prompt_tokens}, Query: {query_tokens}, Buffer: {buffer_tokens}, Available for chunks: {available_chunk_tokens}"
    )

    # 使用统一处理函数处理文本块（包含重排序和截断）
    processed_chunks = await process_chunks_unified(
        query=query,
        unique_chunks=chunks,
        query_param=query_param,
        global_config=global_config,
        source_type="vector",
        chunk_token_limit=available_chunk_tokens,  # 传入动态限制
    )

    # 从处理后的文本块生成引用列表
    reference_list, processed_chunks_with_ref_ids = generate_reference_list_from_chunks(
        processed_chunks
    )

    logger.info(f"Final context: {len(processed_chunks_with_ref_ids)} chunks")

    # 构建 naive 模式的结构化数据（naive 模式没有实体和关系）
    raw_data = convert_to_user_format(
        [],  # naive 模式没有实体
        [],  # naive 模式没有关系
        processed_chunks_with_ref_ids,
        reference_list,
        "naive",
    )

    # 添加完整的元数据
    if "metadata" not in raw_data:
        raw_data["metadata"] = {}
    raw_data["metadata"]["keywords"] = {
        "high_level": [],  # naive 模式没有关键词提取
        "low_level": [],   # naive 模式没有关键词提取
    }
    raw_data["metadata"]["processing_info"] = {
        "total_chunks_found": len(chunks),           # 总共找到的文本块数
        "final_chunks_count": len(processed_chunks_with_ref_ids),  # 最终使用的文本块数
    }

    # 构建文本块上下文（JSONL 格式）
    chunks_context = []
    for i, chunk in enumerate(processed_chunks_with_ref_ids):
        entry = {
            "reference_id": chunk["reference_id"],  # 引用 ID
            "content": chunk["content"],            # 文本块内容
        }
        if chunk.get("content_headings"):
            entry["content_headings"] = chunk["content_headings"]  # 标题路径
        chunks_context.append(entry)

    # 将文本块转换为 JSONL 字符串
    text_units_str = "\n".join(
        json.dumps(text_unit, ensure_ascii=False) for text_unit in chunks_context
    )
    # 构建引用列表字符串
    reference_list_str = "\n".join(
        f"[{ref['reference_id']}] {ref['file_path']}"
        for ref in reference_list
        if ref["reference_id"]
    )

    # 使用提示词模板构建最终上下文
    naive_context_template = PROMPTS["naive_query_context"]
    context_content = naive_context_template.format(
        text_chunks_str=text_units_str,
        reference_list_str=reference_list_str,
    )

    # 如果只需要上下文（用于 aquery_data），直接返回
    if query_param.only_need_context and not query_param.only_need_prompt:
        return QueryResult(content=context_content, raw_data=raw_data)

    # 构建完整的系统提示词
    sys_prompt = sys_prompt_template.format(
        response_type=query_param.response_type,
        user_prompt=user_prompt,
        content_data=context_content,
    )

    user_query = query

    # 如果只需要提示词（用于调试），直接返回
    if query_param.only_need_prompt:
        prompt_content = "\n\n".join([sys_prompt, "---User Query---", user_query])
        return QueryResult(content=prompt_content, raw_data=raw_data)

    # 步骤 3：处理缓存（避免重复调用 LLM）
    args_hash = compute_args_hash(
        query_param.mode,
        query,
        query_param.response_type,
        query_param.top_k,
        query_param.chunk_top_k,
        query_param.max_entity_tokens,
        query_param.max_relation_tokens,
        query_param.max_total_tokens,
        query_param.user_prompt or "",
        query_param.enable_rerank,
        global_config.get("enable_content_headings", False),
        "\n<llm_identity>\n",
        serialize_llm_cache_identity(llm_cache_identity),
    )
    cached_result = await handle_cache(
        hashing_kv, args_hash, user_query, query_param.mode, cache_type="query"
    )
    if cached_result is not None:
        cached_response, _ = cached_result  # 提取内容，忽略时间戳
        logger.info(
            " == LLM cache == Query cache hit, using cached response as query result"
        )
        response = cached_response  # 使用缓存的响应
    else:
        # 步骤 4：调用 LLM 生成答案
        response = await use_model_func(
            user_query,
            system_prompt=sys_prompt,
            history_messages=query_param.conversation_history,  # 对话历史
            enable_cot=True,   # 启用思维链
            stream=query_param.stream,  # 是否流式输出
        )

        # 保存响应到缓存
        if hashing_kv and hashing_kv.global_config.get("enable_llm_cache"):
            queryparam_dict = {
                "mode": query_param.mode,
                "response_type": query_param.response_type,
                "top_k": query_param.top_k,
                "chunk_top_k": query_param.chunk_top_k,
                "max_entity_tokens": query_param.max_entity_tokens,
                "max_relation_tokens": query_param.max_relation_tokens,
                "max_total_tokens": query_param.max_total_tokens,
                "user_prompt": query_param.user_prompt or "",
                "enable_rerank": query_param.enable_rerank,
                "enable_content_headings": global_config.get(
                    "enable_content_headings", False
                ),
            }
            await save_to_cache(
                hashing_kv,
                CacheData(
                    args_hash=args_hash,
                    content=response,
                    prompt=query,
                    mode=query_param.mode,
                    cache_type="query",
                    queryparam=queryparam_dict,
                ),
            )

    # 根据实际响应类型返回统一结果
    if isinstance(response, str):
        # 非流式响应（字符串）
        # 清理响应中可能残留的系统提示词和元数据
        if len(response) > len(sys_prompt):
            response = (
                response[len(sys_prompt) :]
                .replace(sys_prompt, "")
                .replace("user", "")
                .replace("model", "")
                .replace(query, "")
                .replace("<system>", "")
                .replace("</system>", "")
                .strip()
            )

        return QueryResult(content=response, raw_data=raw_data)
    else:
        # 流式响应（AsyncIterator）
        return QueryResult(
            response_iterator=response, raw_data=raw_data, is_streaming=True
        )
