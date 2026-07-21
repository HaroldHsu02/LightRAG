"""两种"无需解析"文档格式的空操作格式处理器

【文件作用】
有些文档不需要真正解析（已经是解析好的内容），
这个文件提供两个"什么都不做"的处理器。

这些是内部（user_selectable=False）解析器，按"格式"调度，
而不是按用户引擎选择：

- ReuseParser 处理 lightrag 格式的行——一个已被某引擎解析
  过且 sidecar 存在的文档。只在恢复/重试时到达（一个完成
  了解析但在后续阶段失败/中断、被拉回解析队列的文档）。
  复用存储的内容 + sidecar 而不是重新解析（原始源文件
  可能已被归档）。
- PassthroughParser 处理 raw 格式的行——插入时逐字提供的
  内容（如对纯字符串的 ainsert）。

【什么是空操作（no-op）？】
no-op = no operation，就是"什么都不做"。这些解析器不真正
解析文件，只是把已有内容包装成统一的 ParseResult 格式。

两者都精确镜像旧版 parse_native 的对应分支（无磁盘写入，
parse_stage_skipped=True，无 parse_engine 键）。
"""

# 支持新式类型注解语法
from __future__ import annotations

# 文档格式常量
from lightrag.constants import FULL_DOCS_FORMAT_LIGHTRAG, FULL_DOCS_FORMAT_RAW
# 解析器基类和上下文/结果类型
from lightrag.parser.base import BaseParser, ParseContext, ParseResult


class ReuseParser(BaseParser):
    """复用已解析（lightrag 格式）文档的 sidecar

    【作用】
    文档之前已经解析过，sidecar 文件还在。这个解析器
    不重新解析，直接复用已有的内容和 sidecar。
    """

    engine_name = "reuse"  # 引擎名

    async def parse(self, ctx: ParseContext) -> ParseResult:
        """复用已解析内容，不重新解析

        参数:
            ctx: 解析上下文

        返回:
            ParseResult: 复用已有内容的解析结果
        """
        # 延迟导入工具函数
        from lightrag.utils_pipeline import (
            sidecar_blocks_path,
            strip_lightrag_doc_prefix,
        )

        # 获取文档格式
        doc_format = ctx.content_data.get("parse_format", FULL_DOCS_FORMAT_LIGHTRAG)
        # 去掉 LightRAG 文档前缀，得到纯文本
        merged_text = strip_lightrag_doc_prefix(
            ctx.content_data.get("content"), doc_format
        )
        # sidecar_location 在历史/异常行上可能缺失；容忍它
        # （blocks_path=""）而不是失败或重新路由到提取。
        blocks_path = (
            sidecar_blocks_path(ctx.content_data.get("sidecar_location")) or ""
        )
        # 返回复用结果（parse_stage_skipped=True 表示跳过了解析阶段）
        return ParseResult(
            doc_id=ctx.doc_id,
            file_path=ctx.file_path,
            parse_format=doc_format,
            content=merged_text,
            blocks_path=blocks_path,
            parse_stage_skipped=True,
        )


class PassthroughParser(BaseParser):
    """逐字透传 raw 格式内容（没有解析器运行）

    【作用】
    用户直接插入纯文本（如 ainsert("一段文字")）时，
    没有文件需要解析，直接把内容原样传递下去。
    """

    engine_name = "passthrough"  # 引擎名

    async def parse(self, ctx: ParseContext) -> ParseResult:
        """直接透传内容，不做任何解析

        参数:
            ctx: 解析上下文

        返回:
            ParseResult: 原样内容的解析结果
        """
        return ParseResult(
            doc_id=ctx.doc_id,
            file_path=ctx.file_path,
            parse_format=FULL_DOCS_FORMAT_RAW,  # raw 格式
            content=ctx.content_data.get("content", ""),  # 原样内容
            blocks_path="",  # 无 sidecar
            parse_stage_skipped=True,  # 跳过解析阶段
        )
