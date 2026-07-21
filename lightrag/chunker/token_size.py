"""固定 Token 窗口分块 —— LightRAG 的默认分块策略

【文件作用】
本文件实现了 LightRAG 的默认文本分块算法：
将长文本分割成固定大小的"窗口"（块），相邻窗口之间有重叠部分。

【什么是分块（Chunking）？】
LLM 有上下文长度限制，不能一次处理整本书。
分块就是把长文档切成小块，每块可以独立处理。
就像把一本书拆成一张张卡片，每张卡片记录一部分内容。

【为什么需要重叠（Overlap）？】
如果直接在固定位置切割，可能会把一个完整的句子切断。
重叠意味着相邻块共享一部分内容，
这样即使切割点不理想，重要信息也不会丢失。

示例（chunk_token_size=10, overlap=3）：
  文本 Token: [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
  块 1: [1,2,3,4,5,6,7,8,9,10]
  块 2: [8,9,10,11,12,13,14,15]  ← 与块 1 重叠 3 个 Token

【两个入口函数】
- chunking_by_token_size: 旧版 6 参数签名（向后兼容）
- chunking_by_fixed_token: 新版文件分块契约签名
"""

from __future__ import annotations  # 支持新式类型注解

from typing import Any  # 类型提示

# 分块 Token 限制超出异常
from lightrag.exceptions import ChunkTokenLimitExceededError
# Tokenizer: Token 编码器/解码器，logger: 日志
from lightrag.utils import Tokenizer, logger


# ==================== 内部辅助函数 ====================


def _trimmed_span(content: str, start: int, end: int) -> tuple[int, int]:
    """返回去除首尾空白后的源文本范围

    【作用】
    分块后的内容会调用 .strip() 去除首尾空白，
    这个函数计算去除空白后对应的源文本位置。

    参数:
        content: 原始文本
        start: 起始位置
        end: 结束位置

    返回:
        tuple: (新的起始位置, 新的结束位置)
    """
    # 确保位置在有效范围内
    start = max(0, min(start, len(content)))
    end = max(start, min(end, len(content)))
    # 跳过开头的空白字符
    while start < end and content[start].isspace():
        start += 1
    # 跳过结尾的空白字符
    while end > start and content[end - 1].isspace():
        end -= 1
    return start, end


def _source_span(content: str, start: int, end: int) -> dict[str, int] | None:
    """创建源文本范围字典

    返回:
        dict | None: {"start": 起始, "end": 结束}，空范围返回 None
    """
    start, end = _trimmed_span(content, start, end)
    if start >= end:  # 空范围
        return None
    return {"start": start, "end": end}


def _token_window_source_span(
    tokenizer: Tokenizer,
    content: str,
    tokens: list[int],
    start_token: int,
    end_token: int,
    *,
    anchor: tuple[int, int],
) -> tuple[dict[str, int] | None, tuple[int, int]]:
    """Map a decoded token window back to its exact source span.

    ``anchor`` is the previous window's *verified* ``(start_token, start_char)``.
    Window starts are monotonically increasing, so instead of re-decoding the whole
    ``tokens[:start_token]`` prefix (O(N) per window → O(N²) overall) we decode only
    the delta ``tokens[anchor_token:start_token]`` (≈ one chunking step) to predict
    the start char. The predicted offset is then verified against ``content`` exactly
    as a full prefix decode would be: byte-level BPE decode is non-concatenative at a
    multi-byte UTF-8 boundary, so a delta can be off by the few chars of one split
    char — the ±32 ``find`` fallback corrects that, and re-anchoring on the verified
    position each call keeps the error from accumulating. Net cost is O(N) total
    while the located span stays byte-exact.

    Returns ``(span, new_anchor)``. On an unlocatable (U+FFFD) window the span is
    ``None`` and the anchor is returned unchanged so the next window still predicts
    from the last verified position.
    """
    anchor_token, anchor_char = anchor
    window = tokenizer.decode(tokens[start_token:end_token])
    if start_token >= anchor_token:
        start = anchor_char + len(tokenizer.decode(tokens[anchor_token:start_token]))
    else:  # non-monotonic caller (not expected) — fall back to a full prefix decode
        start = len(tokenizer.decode(tokens[:start_token]))
    end = start + len(window)
    if content[start:end] != window:
        found = content.find(
            window,
            max(0, start - 32),
            min(len(content), end + 32 + len(window)),
        )
        if found < 0:
            return None, anchor
        start = found
        end = found + len(window)
    return _source_span(content, start, end), (start_token, start)


def _make_chunk(
    *,
    content: str,                      # 块内容
    tokens: int,                       # Token 数量
    order: int,                        # 块顺序索引
    source_span: dict[str, int] | None,  # 源文本范围
    emit_source_span: bool,            # 是否输出源范围
) -> dict[str, Any]:
    """创建一个分块结果字典

    【返回格式】
    {
        "tokens": 123,              # Token 数量
        "content": "块内容...",     # 文本内容
        "chunk_order_index": 0,     # 顺序索引
        "_source_span": {...}       # 可选：源文本位置
    }
    """
    item: dict[str, Any] = {
        "tokens": tokens,
        "content": content.strip(),  # 去除首尾空白
        "chunk_order_index": order,
    }
    # 如果需要且有源范围，添加到结果中
    if emit_source_span and source_span is not None:
        item["_source_span"] = source_span
    return item


# ==================== 主分块函数 ====================


def chunking_by_token_size(
    tokenizer: Tokenizer,              # Token 编码器
    content: str,                      # 要分块的文本内容
    split_by_character: str | None = None,      # 优先按此字符分割（如 "\n\n"）
    split_by_character_only: bool = False,      # 是否只按字符分割（不再细分）
    chunk_overlap_token_size: int = 100,        # 相邻块重叠的 Token 数
    chunk_token_size: int = 1200,               # 每块最大 Token 数
    *,
    _emit_source_span: bool = False,   # 内部参数：是否输出源范围
) -> list[dict[str, Any]]:
    """按 Token 大小分块 —— LightRAG 的默认分块函数

    【算法流程】
    1. 将文本编码为 Token 序列
    2. 如果指定了 split_by_character：
       a. 先按该字符分割成段
       b. 每段如果超过 Token 限制，再按窗口细分
    3. 否则直接按固定窗口分割（带重叠）

    【参数说明】
    - tokenizer: 用于将文本转为 Token（以及解码回来）
    - content: 要分割的原始文本
    - split_by_character: 优先分割字符（如段落分隔符 "\n\n"）
    - split_by_character_only: True 时只按字符分割，超长段落报错
    - chunk_overlap_token_size: 重叠大小（默认 100）
    - chunk_token_size: 块大小（默认 1200）

    返回:
        list[dict]: 分块列表，每块包含 tokens/content/chunk_order_index
    """
    # 第一步：将文本编码为 Token 序列
    tokens = tokenizer.encode(content)
    results: list[dict[str, Any]] = []  # 存储结果

    if split_by_character:
        # === 模式 A: 先按字符分割 ===
        # 例如按 "\n\n"（段落）分割，保持段落完整性
        raw_chunks = content.split(split_by_character)  # 分割成段
        # 记录每段在原文中的位置
        raw_spans: list[tuple[int, int]] = []
        cursor = 0
        for raw_chunk in raw_chunks:
            start = cursor
            end = start + len(raw_chunk)
            raw_spans.append((start, end))
            cursor = end + len(split_by_character)  # 跳过分隔符

        new_chunks = []
        if split_by_character_only:
            # 只按字符分割：超长段落直接报错
            for chunk, (chunk_start, chunk_end) in zip(raw_chunks, raw_spans):
                _tokens = tokenizer.encode(chunk)
                if len(_tokens) > chunk_token_size:
                    # 段落超过 Token 限制，报错
                    logger.warning(
                        "Chunk split_by_character exceeds token limit: len=%d limit=%d",
                        len(_tokens),
                        chunk_token_size,
                    )
                    raise ChunkTokenLimitExceededError(
                        chunk_tokens=len(_tokens),
                        chunk_token_limit=chunk_token_size,
                        chunk_preview=chunk[:120],
                    )
                span = (
                    _source_span(content, chunk_start, chunk_end)
                    if _emit_source_span
                    else None
                )
                new_chunks.append((len(_tokens), chunk, span))
        else:
            # 按字符分割 + 超长段落再细分
            for chunk, (chunk_start, chunk_end) in zip(raw_chunks, raw_spans):
                _tokens = tokenizer.encode(chunk)
                if len(_tokens) > chunk_token_size:
                    # 段落太长，用滑动窗口再分割
                    anchor = (0, 0)  # 源位置锚点
                    for start in range(
                        0, len(_tokens), chunk_token_size - chunk_overlap_token_size
                    ):
                        end_token = min(start + chunk_token_size, len(_tokens))
                        # 将 Token 窗口解码回文本
                        chunk_content = tokenizer.decode(_tokens[start:end_token])
                        span = None
                        if _emit_source_span:
                            span, anchor = _token_window_source_span(
                                tokenizer,
                                chunk,
                                _tokens,
                                start,
                                end_token,
                                anchor=anchor,
                            )
                        # 将段内位置转换为原文位置
                        if span is not None:
                            span = {
                                "start": chunk_start + span["start"],
                                "end": chunk_start + span["end"],
                            }
                        new_chunks.append(
                            (
                                min(chunk_token_size, len(_tokens) - start),
                                chunk_content,
                                span,
                            )
                        )
                else:
                    # 段落不超长，直接使用
                    span = (
                        _source_span(content, chunk_start, chunk_end)
                        if _emit_source_span
                        else None
                    )
                    new_chunks.append((len(_tokens), chunk, span))

        # 将所有段转换为结果格式
        for index, (_len, chunk, span) in enumerate(new_chunks):
            results.append(
                _make_chunk(
                    content=chunk,
                    tokens=_len,
                    order=index,
                    source_span=span,
                    emit_source_span=_emit_source_span,
                )
            )
    else:
        # === 模式 B: 直接按 Token 窗口分割 ===
        # 滑动窗口：每次前进 (chunk_token_size - overlap) 个 Token
        anchor = (0, 0)  # 源位置锚点
        for index, start in enumerate(
            range(0, len(tokens), chunk_token_size - chunk_overlap_token_size)
        ):
            end = min(start + chunk_token_size, len(tokens))  # 窗口结束位置
            # 将 Token 窗口解码回文本
            chunk_content = tokenizer.decode(tokens[start:end])
            span = None
            if _emit_source_span:
                span, anchor = _token_window_source_span(
                    tokenizer, content, tokens, start, end, anchor=anchor
                )
            results.append(
                _make_chunk(
                    content=chunk_content,
                    tokens=min(chunk_token_size, len(tokens) - start),
                    order=index,
                    source_span=span,
                    emit_source_span=_emit_source_span,
                )
            )
    return results


def chunking_by_fixed_token(
    tokenizer: Tokenizer,              # Token 编码器
    content: str,                      # 要分块的文本
    chunk_token_size: int = 1200,      # 每块最大 Token 数
    *,
    chunk_overlap_token_size: int = 100,        # 重叠 Token 数
    split_by_character: str | None = None,      # 优先分割字符
    split_by_character_only: bool = False,      # 是否只按字符分割
    _emit_source_span: bool = False,   # 内部参数
) -> list[dict[str, Any]]:
    """固定 Token 分块器 —— 新版文件分块契约

    【作用】
    与 chunking_by_token_size 实现相同的算法，
    但使用标准的文件分块器签名，
    这样文件分块调度器可以统一调用所有分块策略。

    【为什么有两个函数？】
    - chunking_by_token_size: 旧版签名，向后兼容
    - chunking_by_fixed_token: 新版签名，统一接口
    两者内部实现完全相同。
    """
    # 直接委托给旧版函数
    return chunking_by_token_size(
        tokenizer,
        content,
        split_by_character=split_by_character,
        split_by_character_only=split_by_character_only,
        chunk_overlap_token_size=chunk_overlap_token_size,
        chunk_token_size=chunk_token_size,
        _emit_source_span=_emit_source_span,
    )
